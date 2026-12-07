//! Emit effect-position HIR as C statements and structured control flow.
//!
//! `items.rs` and the program assembler in `lib.rs` enter with the current return
//! context, loop depth, error-channel stack, and declaration catalogs installed.
//! HIR definition IDs, type IDs, and symbols must belong to those same analyzed
//! inputs. Locals and parameters are tracked by module-unique `DefId`, not textual
//! scope lookup; naming, type classification, and expression/store emission remain
//! in `names.rs`, `ty.rs`, and `expr.rs`.
//!
//! Methods append C to the caller's string and update local bindings, temporary
//! names, runtime requirements, and control-flow stacks. Blocks used for effect
//! visit their optional tail once and discard its result if that expression is
//! supported in statement position; arbitrary value-only tails are refused.
//! Value-producing arms are handled separately in `expr.rs`. Loops and plain
//! breakable blocks retain distinct exit targets. `range.rs` owns range nests and
//! `switch.rs` owns pattern-dispatch selection; this is direct HIR emission, not MIR lowering.
//!
//! Unsupported HIR and missing semantic facts return `CodegenError`. Statement
//! dispatch adds the innermost statement's source byte offset to a rejection.
//! Output and emitter state are not transactional: after an error, generation must
//! abandon both. This module performs no I/O or process execution; emitted printing,
//! traps, arena operations, and error-channel transfers happen in the C program.

use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, construct_name, wrap};
use crate::helpers::{Helper, ListOp};
use crate::items::Returns;
use crate::ty::{Elem, Ty, classify, int_width_of_bits};
use crate::{Emitter, Local};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::{
    HirBlock, HirCatch, HirExpression, HirExpressionKind, HirForMode, HirGuard, HirLiteral,
    HirLocal, HirOutputKind, HirRangeKind, HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::{BitsWidth, Primitive, Type};

impl Emitter<'_> {
    /// Append an effect-position block at one additional indentation level.
    ///
    /// Does not emit braces or create a new name scope. Statements and an optional
    /// tail expression are emitted in order; the tail must be supported by
    /// `expr_statement`, which discards any call result. Restores this method's
    /// indentation increment on both success and error, not arbitrary nested state.
    ///
    /// # Errors
    /// Propagates statement/tail rejection errors. Output and nested state may be
    /// partially changed, so an error ends this emission attempt.
    pub(crate) fn block(&mut self, out: &mut String, block: &HirBlock) -> Result<(), CodegenError> {
        self.depth += 1;
        let result = self.block_contents(out, block);
        self.depth -= 1;
        result
    }

    /// Emit statements and an effect-position tail without changing indentation.
    ///
    /// The caller owns C braces and any breakable/error-channel context. A block
    /// returning a value must use the expression emitter instead. An absent tail
    /// emits nothing; a present but unsupported statement expression returns an error.
    fn block_contents(&mut self, out: &mut String, block: &HirBlock) -> Result<(), CodegenError> {
        for (index, statement) in block.statements.iter().enumerate() {
            self.sequence_statement(out, &block.statements[..index], statement)?;
        }
        // Else/elif and plain block tails still execute in effect position.
        // Value-producing conditional arms are read by `Emitter::conditional`
        // instead, so their tail is not emitted here a second time.
        if let Some(tail) = &block.expr {
            self.expr_statement(out, tail)?;
        }
        Ok(())
    }

    /// Emit a statement slice one level deeper, without a block tail.
    ///
    /// The do-while recognizer uses this after separating its synthetic final test.
    /// Like other emission helpers, a failure may leave state partially advanced.
    fn statements(
        &mut self,
        out: &mut String,
        statements: &[HirStatement],
    ) -> Result<(), CodegenError> {
        self.depth += 1;
        for (index, statement) in statements.iter().enumerate() {
            self.sequence_statement(out, &statements[..index], statement)?;
        }
        self.depth -= 1;
        Ok(())
    }

    /// Emit one statement of a lexical sequence, preferring the bulk list fill.
    ///
    /// Detection needs the statements already emitted in this sequence, because
    /// the filled lists must be the fresh empty bindings immediately preceding
    /// the loop. Every other statement keeps the ordinary dispatch.
    fn sequence_statement(
        &mut self,
        out: &mut String,
        preceding: &[HirStatement],
        statement: &HirStatement,
    ) -> Result<(), CodegenError> {
        if self.counted_list_fill(out, preceding, statement)? {
            return Ok(());
        }
        self.statement(out, statement)
    }

    /// Run one statement emitter into a deferred buffer, flushing its declarations first.
    ///
    /// Statement emitters append hoisted C declarations to `stmt_stack_decls` so nested
    /// blocks can put them ahead of their own output. The caller's pending declarations
    /// are restored even when `emit` fails; on success, declarations are written before
    /// the buffered statement text.
    fn with_statement_output<F>(&mut self, out: &mut String, emit: F) -> Result<(), CodegenError>
    where
        F: FnOnce(&mut Self, &mut String) -> Result<(), CodegenError>,
    {
        let saved_decls = std::mem::take(&mut self.stmt_stack_decls);
        let mut stmt_out = String::new();
        let result = emit(self, &mut stmt_out);
        let decls = std::mem::replace(&mut self.stmt_stack_decls, saved_decls);
        result?;
        for decl in decls {
            self.line(out, &decl);
        }
        out.push_str(&stmt_out);
        Ok(())
    }

    /// Lower a constant-append initialization loop to a pre-sized list fill.
    ///
    /// The recognized shape is a zero-based exclusive range loop whose body
    /// appends one scalar literal or earlier immutable local to each empty
    /// mutable list declared immediately before it:
    ///
    /// ```faber
    /// mut list<bool> composite ← []
    /// for exclusive limit { composite.append(false) }
    /// ```
    ///
    /// Each target is rebuilt at its final length with one arena allocation and
    /// one fill, so the generated program runs no per-element push, no capacity
    /// growth and no abandoned growth buffer. A negative implied bound holds no
    /// member and produces the same empty list. Anything not proved here (an
    /// inclusive or stepped range, a noncontiguous or non-empty declaration, an
    /// aliased or captured target, a non-scalar or effectful value, a generator
    /// frame) keeps the ordinary append loop. Returns whether `statement` was
    /// emitted this way.
    fn counted_list_fill(
        &mut self,
        out: &mut String,
        preceding: &[HirStatement],
        statement: &HirStatement,
    ) -> Result<bool, CodegenError> {
        let Some((end, implied, body)) = counted_list_fill_shape(statement) else {
            return Ok(false);
        };
        if self.frame.is_some() || body.expr.is_some() || body.statements.is_empty() {
            return Ok(false);
        }
        // A generator frame stores the bound as a struct field, and the fill
        // below holds it as a plain C temporary.
        if end
            .ty
            .is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::BigInt)))
        {
            return Ok(false);
        }
        let mut fresh: Vec<&HirLocal> = Vec::new();
        for previous in preceding.iter().rev() {
            let HirStatementKind::Local(local) = &previous.kind else {
                break;
            };
            if !fresh_empty_mutable_list(local, self) {
                break;
            }
            fresh.push(local);
        }
        if fresh.len() != body.statements.len() {
            return Ok(false);
        }
        fresh.reverse();
        let mut fills: Vec<(&HirLocal, &HirExpression, Elem)> = Vec::with_capacity(fresh.len());
        for append_stmt in &body.statements {
            let HirStatementKind::Expr(append) = &append_stmt.kind else {
                return Ok(false);
            };
            let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &append.kind else {
                return Ok(false);
            };
            let HirExpressionKind::Path(def_id) = receiver.kind else {
                return Ok(false);
            };
            // The typed catalog row, not a spelling, identifies the append: a
            // neighbouring one-argument list method must keep its own lowering.
            let appended = args.len() == 1
                && receiver.ty.is_some_and(|receiver_ty| {
                    radix_intrinsics::lookup_method_for_type_id(
                        receiver_ty,
                        self.types,
                        self.names.resolve_symbol(*method),
                        args.len(),
                    )
                    .is_some_and(|entry| {
                        matches!(
                            entry.mir_kind,
                            radix_intrinsics::IntrinsicMirKind::Collection(
                                radix_types::MirCollectionOp::Append
                            )
                        )
                    })
                });
            if !appended {
                return Ok(false);
            }
            let Some(&local) = fresh.iter().find(|local| local.def_id == def_id) else {
                return Ok(false);
            };
            if fills.iter().any(|(already, _, _)| already.def_id == def_id) {
                return Ok(false);
            }
            let Some((elem, element_ty)) = fill_element(local, self) else {
                return Ok(false);
            };
            let value = &args[0].expr;
            // Read only an already initialized immutable local, never its initializer.
            let invariant = match value.kind {
                HirExpressionKind::Literal(_) => true,
                HirExpressionKind::Path(id) => preceding.iter().any(|stmt| {
                    matches!(&stmt.kind, HirStatementKind::Local(local)
                        if local.def_id == id && !local.mutable && !local.runtime_provided
                            && local.init.is_some() && !local.is_await
                            && local.ty.is_some_and(|ty| self.types.equals(ty, element_ty))
                            && !self.captured_values.contains(&id) && self.locals.contains_key(&id))
                }),
                _ => false,
            };
            if !invariant
                || !value.ty.is_some_and(|ty| self.types.equals(ty, element_ty))
                || !matches!(
                    elem,
                    Elem::Int
                        | Elem::Bool
                        | Elem::Float
                        | Elem::Float32
                        | Elem::Sized(_)
                        | Elem::Modular(_)
                        | Elem::Saturating(_)
                        | Elem::Bits(_)
                )
            {
                return Ok(false);
            }
            fills.push((local, value, elem));
        }
        if fills.len() != fresh.len()
            || fills.iter().any(|(local, _, _)| {
                self.captured_cells.contains(&local.def_id)
                    || !self.locals.contains_key(&local.def_id)
            })
        {
            return Ok(false);
        }
        self.with_statement_output(out, |this, stmt_out| {
            this.emit_counted_list_fill(stmt_out, &fills, end, implied)
                .map_err(|error| located(error, statement.span.start))
        })?;
        Ok(true)
    }

    /// Append one pre-sized fill block for the lists `fills` names.
    ///
    /// The far bound is held once, exactly as the ordinary range loop holds it,
    /// and the count is its magnitude: an implied zero start only ever ascends,
    /// so a negative endpoint counts nothing. The count is stored through the
    /// same checked `int64_t` conversion the loop binder uses, so a bound beyond
    /// the countable range traps instead of wrapping into a short list. Each
    /// target then receives one allocation at its final length and a byte fill
    /// when the literal's stored bits are all zero, otherwise a tight scalar
    /// fill.
    fn emit_counted_list_fill(
        &mut self,
        out: &mut String,
        fills: &[(&HirLocal, &HirExpression, Elem)],
        end: &HirExpression,
        implied: bool,
    ) -> Result<(), CodegenError> {
        let serial = self.temps;
        self.temps += 1;
        let bound = self.expr(end)?;
        if !matches!(bound.value, Value::Int | Value::Exact) {
            return Err(unsupported("range bound that is not an integer"));
        }
        let end_name = format!("faber_e{serial}");
        let count = format!("faber_c{serial}");
        self.support.need_ints();
        self.support.need(Helper::StoreI64);
        self.line(out, "{");
        self.depth += 1;
        let held = self.hold_c_type("faber_i128", &end_name);
        self.line(out, &format!("const {held} = {};", bound.text));
        let extent = if implied {
            format!("({end_name} < (faber_i128)0 ? (faber_i128)0 : {end_name})")
        } else {
            format!("{end_name} < (faber_i128)0 ? -{end_name} : {end_name}")
        };
        self.line(
            out,
            &format!("const int64_t {count} = faber_store_i64({extent}, \"list fill count\");"),
        );
        for (local, value, elem) in fills {
            let Some(target) = self.locals.get(&local.def_id) else {
                return Err(unsupported("filled list without a C binding"));
            };
            let target = target.name.clone();
            let item = self.element(value, *elem)?;
            let suffix = self.elem_suffix(*elem)?;
            self.support.need(Helper::List(*elem, ListOp::New));
            self.line(
                out,
                &format!("{target} = faber_list_{suffix}_new(faber_a, {count});"),
            );
            if zero_bit_literal(value) && !item.effect {
                self.line(
                    out,
                    &format!(
                        "if ({count} > 0) {{ memset({target}->items, 0, (size_t){count} * sizeof *{target}->items); }}"
                    ),
                );
            } else {
                let index_serial = self.temps;
                self.temps += 1;
                let index = format!("faber_k{index_serial}");
                self.line(
                    out,
                    &format!(
                        "{{ int64_t {index}; for ({index} = 0; {index} < {count}; {index}++) {{ {target}->items[{index}] = {}; }} }}",
                        item.text
                    ),
                );
            }
            self.line(out, &format!("{target}->len = {count};"));
        }
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Append indentation, `text`, and one newline to the output buffer.
    ///
    /// Only the start of `text` is indented; embedded newlines are preserved without
    /// extra indentation. This formats generated source, not runtime output.
    pub(crate) fn line(&self, out: &mut String, text: &str) {
        for _ in 0..self.depth {
            out.push_str("    ");
        }
        out.push_str(text);
        out.push('\n');
    }

    /// Dispatch a statement and attach its byte offset unless a nested error has one.
    pub(crate) fn statement(
        &mut self,
        out: &mut String,
        statement: &HirStatement,
    ) -> Result<(), CodegenError> {
        self.with_statement_output(out, |this, stmt_out| {
            this.statement_kind(stmt_out, statement)
                .map_err(|error| located(error, statement.span.start))
        })
    }

    /// Select the effect emitter for a normalized HIR statement kind.
    ///
    /// `Tacet` intentionally emits nothing; pending thread-return lowering is refused
    /// instead of being approximated by an ordinary C return.
    fn statement_kind(
        &mut self,
        out: &mut String,
        statement: &HirStatement,
    ) -> Result<(), CodegenError> {
        match &statement.kind {
            HirStatementKind::Local(local) => self.local(out, local),
            HirStatementKind::Expr(expr) => self.expr_statement(out, expr),
            HirStatementKind::Return(value) => self.redde(out, value.as_ref()),
            HirStatementKind::ReturnThread(_) => Err(not_yet("return_thread_lowering_pending")),
            HirStatementKind::ReduceNext(next) => self.carried_next(out, next),
            HirStatementKind::ReduceStop => self.carried_stop(out),
            HirStatementKind::UnsupportedReduceStop => {
                Err(radix_codegen_shared::carried_reduce_target_unsupported_named("HirC"))
            }
            HirStatementKind::Break => self.loop_jump(out, "break;"),
            HirStatementKind::Continue => self.loop_jump(out, "continue;"),
            HirStatementKind::Pass => Ok(()),
            HirStatementKind::IncDec(inc_dec) => self.inc_dec(out, inc_dec),
            HirStatementKind::Guard(custodi) => self.custodi(out, custodi),
        }
    }

    /// Emit an already-selected `break;` or `continue;` for the active exit context.
    ///
    /// A break from a plain breakable block at the current loop depth uses its
    /// synthetic exit label. Other jumps require an enclosing loop. Pattern dispatch
    /// conservatively avoids C switches around source breaks so they keep this target.
    fn loop_jump(&mut self, out: &mut String, text: &str) -> Result<(), CodegenError> {
        // `rumpe` leaves the innermost breakable scope: a plain `fac` block
        // when one is open inside the innermost loop, else the loop. A C
        // `break` binds to the loop only, so a block exit is a `goto`.
        if text == "break;"
            && let Some((depth, label, used)) = self.fac_exits.last_mut()
            && *depth == self.loops
        {
            *used = true;
            let jump = format!("goto {label};");
            self.line(out, &jump);
            return Ok(());
        }
        if self.loops == 0 {
            return Err(unsupported("loop jump outside a loop"));
        }
        self.line(out, text);
        Ok(())
    }

    /// Emit a return consistent with the current function/entry result context.
    ///
    /// A valueless entry return becomes status zero; a void function returns without
    /// a value. Value returns settle into the recorded result class, rejecting a
    /// mismatched carrier rather than silently applying C conversions. A missing or
    /// unexpected return value is rejected even if analysis should have caught it.
    fn redde(
        &mut self,
        out: &mut String,
        value: Option<&HirExpression>,
    ) -> Result<(), CodegenError> {
        match (self.returns, value) {
            (Returns::Main, None) => self.line(out, "return 0;"),
            (Returns::Void, None) => self.line(out, "return;"),
            (Returns::Generator(_), None) => {
                self.line(out, "faber_g->state = -1;");
                self.line(out, "return 0;");
            }
            (Returns::Value(class), Some(value)) => {
                let operand = self.store_source(value, class)?;
                let operand = self.settle(operand, class)?;
                if operand.value != crate::expr::Value::from(class) {
                    return Err(unsupported("value stored without a store check"));
                }
                let result_expr = if let Some(sret) = self.current_sret.clone() {
                    if self.in_static_closure {
                        self.sret_closure_return_expr(&sret, &operand.text)?
                    } else if matches!(class, Ty::Class(_) | Ty::Opt(crate::ty::Inner::Class(_))) {
                        let name = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        let c_type = self.c_type(class)?;
                        let stored = self.sret_store_borrowed_expr(
                            &sret,
                            "faber_sret",
                            &name,
                            "faber_borrows",
                            "faber_borrow_used",
                        )?;
                        format!(
                            "(__extension__ ({{ {c_type} {name} = ({}); faber_sret_is_borrowed({name}, faber_borrows, faber_borrow_used) ? {name} : {stored}; }}))",
                            operand.text
                        )
                    } else {
                        self.sret_store_borrowed_expr(
                            &sret,
                            "faber_sret",
                            &operand.text,
                            "faber_borrows",
                            "faber_borrow_used",
                        )?
                    }
                } else {
                    operand.text
                };
                self.line(out, &format!("return {result_expr};"));
            }
            (Returns::Main | Returns::Void | Returns::Generator(_), Some(_)) => {
                return Err(unsupported(
                    "return with a value from a function without one",
                ));
            }
            (Returns::Value(_), None) => {
                return Err(unsupported(
                    "return without a value from a function with one",
                ));
            }
        }
        Ok(())
    }

    /// Whether `expr` is a direct call to a collected finite async function.
    ///
    /// C's run-to-completion route represents that future by its resolved payload, but only
    /// at an explicit await-binding. Imported calls, function values and async generators are
    /// not finite async calls and therefore do not satisfy this predicate.
    fn local_finite_async_call(&self, expr: &HirExpression) -> Option<radix_hir::DefId> {
        let HirExpressionKind::Call(callee, ..) = &expr.kind else {
            return None;
        };
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return None;
        };
        self.functions
            .get(def_id)
            .is_some_and(|function| function.is_async && function.receiver.is_none())
            .then_some(*def_id)
    }

    /// Declare and register a local from its resolved or initializer-inferred type.
    ///
    /// Await-related and unknown runtime-provided bindings are rejected. Initialized
    /// locals apply copy semantics, settle the storage class, and retain folded
    /// integer constants only for immutable bindings. `local.ty` takes precedence
    /// over the initializer's type; both absent is an error, not a default C type.
    /// Deferred locals rely on prior definite-assignment analysis; they are writable
    /// C cells without initializers and carry no reusable constant fact.
    fn local(&mut self, out: &mut String, local: &HirLocal) -> Result<(), CodegenError> {
        // The entry's arguments are the one runtime-provided binding.
        let entry_args = local.init.is_none() && self.entry_args == Some(local.name);
        // A CLI entry's record variable: the prelude already parsed argv into
        // it, so this statement registers the binding for field reads and
        // writes nothing.
        if entry_args && self.cli_entry_var.is_some() {
            let var = self
                .cli_entry_var
                .clone()
                .ok_or_else(|| unsupported("CLI entry without a parsed record variable"))?;
            self.cli_bindings.insert(local.def_id, (0, var));
            return Ok(());
        }
        let awaited_async_function = if local.is_await {
            Some(
                local
                    .init
                    .as_ref()
                    .and_then(|init| self.local_finite_async_call(init))
                    .ok_or_else(|| not_yet("await without a local finite async call"))?,
            )
        } else {
            None
        };
        if (local.runtime_provided && !entry_args) || local.await_store.is_some() {
            return Err(not_yet("await or runtime-provided binding"));
        }
        // A lane-body range bracket is an alias, not storage: each dropped axis is
        // evaluated once into an `int64_t` temp and the view carries the kept windows.
        // Reads through the local fold into the base parameter's row-major coordinates.
        if self.lane_store_log.is_some()
            && let Some(init) = &local.init
            && let Some((base, base_id, slots)) = crate::lane_kernel::lane_slice_slots(init)
            && base
                .ty
                .and_then(|ty| crate::tensor::tensor_shape_rank(self.types, ty))
                == Some(slots.len())
        {
            let Some(Local {
                ty: Ty::Tensor(elem),
                ..
            }) = self.locals.get(&base_id)
            else {
                return Err(unsupported("lane slice binding outside a tensor parameter"));
            };
            let elem = *elem;
            let mut axes = Vec::with_capacity(slots.len());
            for slot in slots {
                match slot {
                    crate::lane_kernel::LaneSliceSlot::Kept { start, step } => {
                        axes.push(crate::lane_kernel::SliceAxis::Kept { start, step });
                    }
                    crate::lane_kernel::LaneSliceSlot::Dropped(expr) => {
                        let operand = self.expr(expr)?;
                        if !matches!(operand.value, Value::Int | Value::Exact) {
                            return Err(unsupported(
                                "lane slice coordinate that is not an integer",
                            ));
                        }
                        let operand = self.fit(operand)?;
                        let temp = format!("faber_s{}", self.temps);
                        self.temps += 1;
                        self.line(
                            out,
                            &format!("int64_t {temp} = (int64_t)({});", operand.text),
                        );
                        axes.push(crate::lane_kernel::SliceAxis::Dropped(temp));
                    }
                }
            }
            self.lane_slice_views.insert(
                local.def_id,
                crate::lane_kernel::LaneSliceView {
                    base: base_id,
                    elem,
                    axes,
                },
            );
            return Ok(());
        }
        let Some(ty) = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
        else {
            return Err(unsupported("local without a resolved type"));
        };
        let class = classify(self.type_view(), ty)?;
        // Keep the inferred interval in a cell large enough for subsequent reads.
        // Explicit declarations still take their normal checked store path.
        let inferred_slot = self.inferred_wide_slot(local, class);
        let class = inferred_slot.map_or(class, |(class, _, _)| class);
        if local.size == radix_hir::HirLocalSize::Runtime && class != Ty::Int {
            return Err(not_yet("runtime size lift without a plain integer C cell"));
        }
        // Copy changes the binding operation, not its cell representation. The
        // declared type carries that marker even when the initializer does not.
        let copy = crate::ty::is_copy_marker(self.types, ty);
        let Some(init) = &local.init else {
            if entry_args && class == Ty::List(crate::ty::Elem::Text) {
                return self.entry_arguments(out, local);
            }
            // A deferred binding (`const int pending` then `pending ← 7`): the
            // frontend proves it is assigned before any read, so the C cell is
            // declared without an initializer and written once. It is declared
            // writable so that one store compiles.
            self.need_class(class);
            let Some(kind) = self.names.binding_kind(local.def_id) else {
                return Err(unsupported("local the name catalog does not classify"));
            };
            let raw = self.names.resolve_symbol(local.name);
            let name = self.scope.claim(&prefixed_binding_name(kind, raw));
            // A captured `mut` local is an arena cell, so an escaping closure keeps it
            // alive and every read and store goes through the pointer.
            let cell = self.captured_cells.contains(&local.def_id);
            let held = if cell {
                self.support.need(Helper::Arena);
                let c_type = self
                    .c_type(class)
                    .map_err(|_| not_yet("closure capturing a mutable binding of this class"))?;
                format!("{c_type} *{name} = faber_alloc(faber_a, sizeof *{name});")
            } else {
                self.hold(class, &name, true)?
            };
            if cell {
                self.line(out, &held);
            } else if self.frame.is_none() {
                self.line(out, &format!("{held};"));
            }
            let name = if cell {
                name
            } else if self.frame.is_some() {
                held
            } else {
                name
            };
            self.mutable_defs.insert(local.def_id);
            if cell {
                self.ref_params.insert(local.def_id);
            }
            self.locals.insert(
                local.def_id,
                Local {
                    name,
                    ty: class,
                    constant: None,
                },
            );
            return Ok(());
        };
        let value =
            if let (Ty::List(elem), HirExpressionKind::Array(elements)) = (class, &init.kind) {
                self.list_literal_with_elem(init, elements, elem, !self.is_fixed_list_type(ty))?
            } else if let Some((class, source, site)) = inferred_slot {
                let value = self.store_source(source, class)?;
                if class == Ty::WideInt {
                    value
                } else {
                    self.store(value, class, site)?
                }
            } else if local.is_await {
                let previous =
                    std::mem::replace(&mut self.awaiting_async_function, awaited_async_function);
                let result = self.expr(init);
                self.awaiting_async_function = previous;
                result?
            } else {
                self.store_source(init, class)?
            };
        let value = if copy {
            self.copy_value(value, Some(ty))?
        } else {
            value
        };
        let value = self.store_value(value, class)?;
        self.need_class(class);
        let Some(kind) = self.names.binding_kind(local.def_id) else {
            return Err(unsupported("local the name catalog does not classify"));
        };
        let raw = self.names.resolve_symbol(local.name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        // A captured `mut` local is an arena cell, declared and then stored through.
        let cell = local.mutable && self.captured_cells.contains(&local.def_id);
        let held = if cell {
            self.support.need(Helper::Arena);
            let c_type = self
                .c_type(class)
                .map_err(|_| not_yet("closure capturing a mutable binding of this class"))?;
            format!(
                "{c_type} *{name} = faber_alloc(faber_a, sizeof *{name}); *{name} = {};",
                value.text
            )
        } else {
            self.hold(class, &name, local.mutable)?
        };
        let line = if cell {
            held.clone()
        } else {
            format!("{held} = {};", value.text)
        };
        self.line(out, &line);
        let name = if cell {
            name
        } else if self.frame.is_some() {
            held
        } else {
            name
        };
        if local.size == radix_hir::HirLocalSize::Runtime {
            self.support.need(Helper::Trap);
            let reason = format!("faber_size_error_{}", self.temps);
            self.temps += 1;
            let trap = crate::trap::c_trap(
                &reason,
                radix_runtime_contract::trap::TrapKind::ProgramLogic,
            );
            self.line(
                out,
                &format!(
                    "if ({name} < 0) {{ char {reason}[96]; \
                     (void)snprintf({reason}, sizeof {reason}, \
                     \"size lift must be non-negative: %\" PRId64, {name}); {trap}; }}"
                ),
            );
        }
        if local.mutable {
            self.mutable_defs.insert(local.def_id);
            if cell {
                self.ref_params.insert(local.def_id);
            }
        }
        if !local.mutable
            && let Some((Ty::WideInt, source, _)) = inferred_slot
            && let Some(bounds) = self.exact_i128_interval(source)
        {
            self.range_bounds.insert(local.def_id, bounds);
        }
        let constant = if local.mutable { None } else { value.constant };
        self.locals.insert(
            local.def_id,
            Local {
                name,
                ty: class,
                constant,
            },
        );
        Ok(())
    }

    /// Select an inferred declaration's exact carrier from its checked source interval.
    /// Explicit declarations do not carry this inferred declaration store node.
    fn inferred_wide_slot<'local>(
        &self,
        local: &'local HirLocal,
        class: Ty,
    ) -> Option<(Ty, &'local HirExpression, &'local radix_hir::HirStoreSite)> {
        if class != Ty::Int {
            return None;
        }
        let init = local.init.as_ref()?;
        let HirExpressionKind::Conversion {
            source,
            implicit: Some(site),
            route: None,
            recovery: None,
            ..
        } = &init.kind
        else {
            return None;
        };
        // Only an inferred declaration's initializer carries this checked store node;
        // a declared `let int x ← …` reaches the cell through the pending-store path.
        if site.kind != radix_hir::HirStoreKind::Declaration || site.slot != Some(local.name) {
            return None;
        }
        let Some((lo, hi)) = self.exact_i128_interval(source) else {
            return self
                .has_wide_inferred_origin(source)
                .then(|| (Ty::WideInt, source.as_ref(), site));
        };
        if lo >= 0 && hi > i64::MAX as i128 && hi <= u64::MAX as i128 {
            Some((Ty::Sized(crate::ty::IntWidth::U64), source.as_ref(), site))
        } else if lo < i64::MIN as i128
            || hi > u64::MAX as i128
            || (lo < 0 && hi > i64::MAX as i128)
        {
            Some((Ty::WideInt, source.as_ref(), site))
        } else {
            None
        }
    }

    /// Bind entry arguments after the program name as an arena-backed text list.
    ///
    /// The caller has recognized the entry's runtime-provided binding and text-list
    /// class. This records `uses_args` so the assembler gives `main` argc/argv, and
    /// registers the same local metadata as an ordinary declaration. The runtime
    /// copies each argument into counted text storage; an invocation with no user
    /// arguments produces a nonnull, empty list rather than an absent value.
    fn entry_arguments(&mut self, out: &mut String, local: &HirLocal) -> Result<(), CodegenError> {
        let Some(kind) = self.names.binding_kind(local.def_id) else {
            return Err(unsupported("local the name catalog does not classify"));
        };
        let raw = self.names.resolve_symbol(local.name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        let class = Ty::List(crate::ty::Elem::Text);
        self.need_class(class);
        self.support.need(Helper::List(
            crate::ty::Elem::Text,
            crate::helpers::ListOp::Push,
        ));
        self.uses_args = true;
        let declaration = self.declare(class, &name, local.mutable)?;
        self.line(
            out,
            &format!("{declaration} = faber_argv_text(faber_a, argc, argv);"),
        );
        self.locals.insert(
            local.def_id,
            Local {
                name,
                ty: class,
                constant: None,
            },
        );
        Ok(())
    }

    /// Append an expression used for effects, not for its resulting value.
    ///
    /// Handles calls, assignments, printing, control flow, failure transfer, and
    /// traps. Nonvoid calls explicitly discard their result; unsupported value-only
    /// forms are not emitted as arbitrary C expression statements. Loop and dispatch
    /// implementations are delegated to their owning helpers.
    ///
    /// # Errors
    /// Returns named rejections for unsupported forms or missing/wrong classes, and
    /// propagates failures from delegated expression, store, and control emitters.
    /// Unlike `statement`, this entry does not itself attach a source offset.
    pub(crate) fn expr_statement(
        &mut self,
        out: &mut String,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        self.with_statement_output(out, |this, stmt_out| {
            this.expr_statement_inner(stmt_out, expr)
        })
    }

    fn expr_statement_inner(
        &mut self,
        out: &mut String,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
            && let Some(receiver_ty) = receiver.ty
            && matches!(classify(self.type_view(), receiver_ty), Ok(Ty::Tensor(_)))
            && radix_intrinsics::lookup_method_for_type_id(
                receiver_ty,
                self.types,
                self.names.resolve_symbol(*method),
                args.len(),
            )
            .is_some_and(|entry| {
                matches!(
                    entry.mir_kind,
                    radix_intrinsics::IntrinsicMirKind::Collection(
                        radix_types::MirCollectionOp::TensorMath(_)
                            | radix_types::MirCollectionOp::TensorReshape
                            | radix_types::MirCollectionOp::TensorSlice
                    )
                )
            })
        {
            let value = self.expr(expr)?;
            if let Value::Tensor(elem) = value.value {
                let marker = elem.marker();
                self.line(out, &format!("{{ faber_tensor_{marker} faber_discarded_math = {}; faber_tensor_{marker}_release(&faber_discarded_math); }}", value.text));
                return Ok(());
            }
            return Err(unsupported("tensor math result is not a tensor"));
        }
        if self.discard_binding_exprs.contains(&expr.id) {
            let value = self.expr(expr)?;
            let line = if value.value == Value::Void {
                format!("{};", value.text)
            } else {
                format!("(void){};", value.text)
            };
            self.line(out, &line);
            return Ok(());
        }
        if let HirExpressionKind::MethodCall(receiver, method, type_args, args, arm) = &expr.kind
            && self.names.resolve_symbol(*method) == "reple"
            && type_args.is_empty()
            && arm.is_none()
            && args.len() == 1
            && let Some(receiver_ty) = receiver.ty
            && let Ty::Tensor(elem) = classify(self.type_view(), receiver_ty)?
        {
            let value = self.tensor_method(receiver, *method, args, elem, true, expr.ty)?;
            self.line(out, &format!("{};", value.text));
            return Ok(());
        }
        match &expr.kind {
            HirExpressionKind::Yield(value) => self.yield_statement(out, value),
            HirExpressionKind::Output(kind, args) => self.print(out, *kind, args),
            HirExpressionKind::Throw(value) => self.throw(out, value),
            HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..)
            | HirExpressionKind::Conversion { .. } => {
                let value = self.expr(expr)?;
                let line = if value.value == Value::Void {
                    format!("{};", value.text)
                } else {
                    format!("(void){};", value.text)
                };
                self.line(out, &line);
                Ok(())
            }
            HirExpressionKind::Assign(place, value) => self.assign(out, place, value),
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => self.conversion_statement(out, target, source, params, recovery.as_deref()),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.si(
                out,
                cond,
                then_block,
                then_catch.as_deref(),
                else_block.as_ref(),
            ),
            HirExpressionKind::While(cond, body) => self.dum(out, cond, body),
            HirExpressionKind::For {
                mode: HirForMode::Ref,
                filum: _,
                binding,
                binding_name,
                iter,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable,
                ..
            } => {
                let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                    body,
                    *guard_prelude_len,
                    guard.as_ref(),
                    filter.as_deref(),
                    expr.ty,
                );
                self.itera_de(
                    out,
                    (*binding, *binding_name),
                    iter,
                    materialized.as_ref(),
                    *mutable,
                )
            }
            HirExpressionKind::For {
                mode: HirForMode::From,
                coordinates,
                // Kernel launch lowering is handled by the kernel/grid route; a stand-alone
                // host lane loop first gets the shared conservative admission query.
                filum,
                binding,
                binding_name,
                iter,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable,
                ..
            } => {
                if filum.is_some() && self.try_host_lane_loop(out, expr)? {
                    return Ok(());
                }
                let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                    body,
                    *guard_prelude_len,
                    guard.as_ref(),
                    filter.as_deref(),
                    expr.ty,
                );
                self.itera(
                    out,
                    coordinates,
                    (*binding, *binding_name),
                    iter,
                    materialized.as_ref(),
                    *mutable,
                )
            }
            HirExpressionKind::For {
                mode: HirForMode::Range,
                coordinates,
                filum: _,
                binding,
                binding_name,
                iter,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable,
                ..
            } if coordinates.is_empty() => {
                let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                    body,
                    *guard_prelude_len,
                    guard.as_ref(),
                    filter.as_deref(),
                    expr.ty,
                );
                self.range_loop(
                    out,
                    (*binding, *binding_name),
                    iter,
                    materialized.as_ref(),
                    *mutable,
                )
            }
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                mutable,
            } => {
                let ranges: Vec<&HirExpression> = ranges.iter().collect();
                self.range_product(out, &ranges, bindings, body, *mutable)
            }
            HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable,
                thread,
            } => {
                if thread.is_some() {
                    return Err(unsupported("thread lane on a lockstep walk"));
                }
                let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                    body,
                    *guard_prelude_len,
                    guard.as_ref(),
                    filter.as_deref(),
                    expr.ty,
                );
                self.lockstep(
                    out,
                    sources,
                    coordinates,
                    bindings,
                    materialized.as_ref(),
                    *mutable,
                )
            }
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => self.switch(out, scrutinees, arms),
            HirExpressionKind::Block(block) => self.plain_block(out, block),
            HirExpressionKind::Handled { body, catch } => self.handled(out, body, catch),
            HirExpressionKind::SinkInto { sink, item } => self.sink_into(out, sink, item),
            HirExpressionKind::CopyInto { target, value } => self.copy_into(out, target, value),
            HirExpressionKind::Loop(block) => self.loop_block(out, block),
            HirExpressionKind::Panic(message) => {
                let message = self.expr(message)?;
                if message.value != Value::Text {
                    return Err(unsupported("panic with a message that is not text"));
                }
                self.support.need(Helper::Trap);
                self.line(out, &format!("faber_abort_dynamic({});", message.text));
                Ok(())
            }
            HirExpressionKind::Assert(cond, message) => {
                self.assertion(out, cond, message.as_deref())
            }
            other => Err(not_yet(construct_name(other))),
        }
    }

    /// Emit `place ⇇ item` as one mutation statement: an append for a list
    /// (duplicates kept) and an insert for a set (no-op when present). The
    /// item follows the receiver's element store rule; receiver and item are
    /// sequenced so the sink order stays left to right. A bounded receiver's
    /// capacity is not rechecked here: the sink family's contract rules are
    /// analysis-side, and the runtime push covers the admitted element.
    ///
    /// # Errors
    /// Rejects a sink place that is not a list or a set; propagates item
    /// store and sequencing errors.
    fn sink_into(
        &mut self,
        out: &mut String,
        sink: &HirExpression,
        item: &HirExpression,
    ) -> Result<(), CodegenError> {
        let place = self.expr(sink)?;
        let (call, prelude) = match place.value {
            Value::List(elem) => {
                if matches!(elem, crate::ty::Elem::Tensor(_)) {
                    return Err(not_yet("sink into a list of tensors"));
                }
                let item = self.element(item, elem)?;
                let mut operands = [place, item];
                let prelude = self.sequence(&mut operands)?;
                let [place, item] = operands;
                self.support.need(Helper::List(elem, ListOp::Push));
                (
                    format!(
                        "faber_list_{}_push(faber_a, {}, {});",
                        self.elem_suffix(elem)?,
                        place.text,
                        item.text
                    ),
                    prelude,
                )
            }
            Value::Set(elem) => {
                let item = self.element(item, elem)?;
                let mut operands = [place, item];
                let prelude = self.sequence(&mut operands)?;
                let [place, item] = operands;
                self.support.need(Helper::List(elem, ListOp::New));
                (
                    format!(
                        "faber_set_{}_add(faber_a, {}, {});",
                        self.elem_suffix(elem)?,
                        place.text,
                        item.text
                    ),
                    prelude,
                )
            }
            _ => return Err(not_yet("sink into a place that is not a list or a set")),
        };
        self.line(out, &wrap(&prelude, &call));
        Ok(())
    }

    /// Emit `target ⇇ value` as one in-place copy into the target's existing tensor
    /// storage; the storage identity of the target is preserved, and `value` is
    /// evaluated exactly once (crates/radix-hir/src/nodes.rs, `CopyInto`). The MIR
    /// order is target first, then value (crates/radix-mir-lower/src/lower/expr.rs,
    /// `visit_copy_into_expr`); this emitter sequences the operands the same way
    /// `sink_into` does, so a side-effecting operand keeps its left-to-right slot.
    /// A value that is itself fresh tensor arithmetic is released by the copy, the
    /// same handoff the tensor methods and arithmetic use.
    ///
    /// # Errors
    /// Rejects a target or value that is not a tensor, and mismatched element
    /// families; propagates operand and sequencing errors.
    fn copy_into(
        &mut self,
        out: &mut String,
        target: &HirExpression,
        value: &HirExpression,
    ) -> Result<(), CodegenError> {
        let place = self.expr(target)?;
        let source = self.expr(value)?;
        let elem = match (&place.value, &source.value) {
            (Value::Tensor(a), Value::Tensor(b)) if a == b => *a,
            _ => return Err(not_yet("copy into a place that is not a tensor")),
        };
        let mut operands = [place, source];
        let prelude = self.sequence(&mut operands)?;
        let [place, source] = operands;
        self.support.need(Helper::Tensor(elem.family()));
        self.support.need(Helper::TensorCopy(elem.family()));
        let release = u8::from(crate::tensor::is_fresh_tensor(
            value, self.names, self.types,
        ));
        let call = format!(
            "faber_tensor_{}_copy_into({}, {}, {release}u);",
            elem.marker(),
            place.text,
            source.text
        );
        // Statement position needs no expression wrapper: the sequenced operands are
        // already consecutive statements, and a wrapped prelude would lose the trailing
        // separator and trap a failable source's handler jump inside a statement
        // expression.
        self.line(out, &format!("{prelude}{call}"));
        Ok(())
    }

    /// Settle an error payload and leave through the nearest installed channel.
    ///
    /// Requires a current function with a declared error class, even inside a local
    /// handler. Local channels use their handler label; otherwise the payload goes
    /// through `faber_e` and the function's `faber_fail` path. The channel ABI stores
    /// the payload as `const void *`; this is not a general scalar error container.
    fn throw(&mut self, out: &mut String, value: &HirExpression) -> Result<(), CodegenError> {
        let channel = self.channels.last().cloned();
        let function_error = self
            .current
            .and_then(|def_id| self.functions.get(&def_id))
            .and_then(|function| function.err)
            .or(self.lane_fault_class);
        let error_class = channel
            .as_ref()
            .and_then(|channel| self.channel_types.get(channel).copied())
            .unwrap_or(function_error);
        if channel.is_none() && error_class.is_none() {
            return Err(unsupported("throw without an error channel"));
        }
        let value = self.expr(value)?;
        let value = if let Some(error_class) = error_class {
            self.settle(value, error_class)?
        } else {
            value
        };
        if error_class.is_some_and(|class| value.value != Value::from(class)) {
            return Err(unsupported("error payload stored without a store check"));
        }
        if self.lane_store_log.is_some() {
            self.line(
                out,
                &format!(
                    "*fault_lane = linear; *fault_error = (void *)({}); return 1;",
                    value.text
                ),
            );
            return Ok(());
        }
        if let Some(channel) = channel {
            self.channel_handlers.insert(channel.clone());
            self.line(
                out,
                &format!(
                    "{channel} = (faber_chan){{true, (const void *)({})}};",
                    value.text
                ),
            );
            self.line(out, &format!("goto {channel}_handler;"));
        } else {
            self.line(
                out,
                &format!(
                    "*faber_e = (faber_chan){{true, (const void *)({})}};",
                    value.text
                ),
            );
            self.line(out, "goto faber_fail;");
        }
        Ok(())
    }

    /// Emit a handled body with a local channel and conditional catch arm.
    ///
    /// The body runs with its channel installed. It is popped before the catch is
    /// emitted so failures in the catch propagate outward, not back into itself.
    /// Handler labels are written only when an emitted transfer referenced them.
    /// The channel stack is checked with a debug assertion when the body completes.
    /// Its own channel push and indentation increments are balanced on reported
    /// errors, but nested state, emitted text, locals, and helpers are not rolled back.
    fn handled(
        &mut self,
        out: &mut String,
        body: &HirBlock,
        catch: &HirCatch,
    ) -> Result<(), CodegenError> {
        let channel = format!("faber_c{}", self.temps);
        self.temps += 1;
        let handler = format!("{channel}_handler");
        self.line(out, "{");
        self.depth += 1;
        self.line(out, &format!("faber_chan {channel} = {{false, NULL}};"));
        let channel_type = catch
            .binding_ty
            .and_then(|ty| classify(self.type_view(), ty).ok());
        self.channels.push(channel.clone());
        self.channel_types.insert(channel.clone(), channel_type);
        let body_result = self.block_contents(out, body);
        self.channel_types.remove(&channel);
        let popped = self.channels.pop();
        debug_assert_eq!(popped.as_deref(), Some(channel.as_str()));
        if let Err(error) = body_result {
            self.depth -= 1;
            self.line(out, "}");
            return Err(error);
        }
        if !self.channel_handlers.remove(&channel) {
            // No emitted operation can transfer to this handler. In particular, a
            // non-failable body may leave the catch payload type unknown.
            self.depth -= 1;
            self.line(out, "}");
            return Ok(());
        }
        self.line(out, &format!("{handler}:;"));
        self.line(out, &format!("if ({channel}.set) {{"));
        self.depth += 1;
        let catch_result = self.catch_binding(out, catch, &channel);
        let catch_result = catch_result.and_then(|()| self.block_contents(out, &catch.body));
        self.depth -= 1;
        self.line(out, "}");
        self.depth -= 1;
        self.line(out, "}");
        catch_result
    }

    /// Declare a catch local by casting the channel payload to its analyzed class.
    ///
    /// Requires a resolved catch type and a name-catalog binding. Registration uses
    /// the catch's `DefId`; channel creation and presence testing belong to `handled`.
    fn catch_binding(
        &mut self,
        out: &mut String,
        catch: &HirCatch,
        channel: &str,
    ) -> Result<(), CodegenError> {
        let Some(ty) = catch.binding_ty else {
            return Err(unsupported("catch binding without a resolved type"));
        };
        // An unpinned payload (the analysis's ignotum) has no C carrier to
        // declare. Leave the name out of the locals: a handler that reads it
        // refuses by name, and a handler that only runs on the fault — the
        // loop-continue shape — needs nothing.
        {
            let mut raw = self.types.peel_access_marker(ty).1;
            while let Type::Alias(_, inner) = self.types.get(raw) {
                raw = *inner;
            }
            if matches!(self.types.get(raw), Type::Primitive(Primitive::Unknown)) {
                return Ok(());
            }
        }
        let class = classify(self.type_view(), ty)?;
        self.need_class(class);
        let c_type = self.c_type(class)?;
        let Some(kind) = self.names.binding_kind(catch.binding_def_id) else {
            return Err(unsupported(
                "catch binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(catch.binding_name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        let declaration = self.declare(class, &name, false)?;
        self.line(out, &format!("{declaration} = ({c_type}){channel}.value;"));
        self.locals.insert(
            catch.binding_def_id,
            Local {
                name,
                ty: class,
                constant: None,
            },
        );
        Ok(())
    }

    /// Emit a statement block, adding a synthetic exit target when it is breakable.
    ///
    /// The target records current loop depth so a nested loop's break is not captured
    /// by this block. Its trailing label is emitted only if `loop_jump` used it.
    fn plain_block(&mut self, out: &mut String, block: &HirBlock) -> Result<(), CodegenError> {
        let scope = block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_scope);
        if scope {
            let label = format!("faber_x{}", self.temps);
            self.temps += 1;
            self.fac_exits.push((self.loops, label, false));
        }
        self.line(out, "{");
        let result = self.block(out, block);
        self.line(out, "}");
        if scope && let Some((_, label, used)) = self.fac_exits.pop() {
            result?;
            if used {
                self.line(out, &format!("{label}:;"));
            }
            return Ok(());
        }
        result
    }

    /// Recognize the normalized do-while tail, otherwise emit an infinite loop.
    ///
    /// An exact trailing `if (!cond) { break }` becomes C `do ... while (cond)`:
    /// source `continue` must pass through that test rather than skip it. This is
    /// structural recognition, not a presentation-side witness. Value tails are
    /// rejected because this statement path has no loop-result storage.
    fn loop_block(&mut self, out: &mut String, block: &HirBlock) -> Result<(), CodegenError> {
        if block.expr.is_some() {
            return Err(not_yet("loop with a value"));
        }
        let test = block.statements.split_last().and_then(|(last, rest)| {
            let HirStatementKind::Expr(HirExpression {
                kind:
                    HirExpressionKind::If {
                        cond,
                        then_block,
                        then_catch: None,
                        else_block: None,
                    },
                ..
            }) = &last.kind
            else {
                return None;
            };
            let HirExpressionKind::Unary(radix_hir::HirUnOp::Not, inner) = &cond.kind else {
                return None;
            };
            let only_break = then_block.expr.is_none()
                && matches!(
                    then_block.statements.as_slice(),
                    [HirStatement {
                        kind: HirStatementKind::Break,
                        ..
                    }]
                );
            only_break.then_some((rest, inner))
        });
        self.loops += 1;
        let result = if let Some((rest, cond)) = test {
            self.line(out, "do {");
            let body = self.statements(out, rest);
            self.loops -= 1;
            body?;
            let test = self.condition(cond)?;
            self.line(out, &format!("}} while {test};"));
            return Ok(());
        } else {
            self.line(out, "for (;;) {");
            self.block(out, block)
        };
        self.loops -= 1;
        result?;
        self.line(out, "}");
        Ok(())
    }

    /// Emit a truth check with an aborting failure branch.
    ///
    /// `None` selects the literal `assertion failed`; a supplied message must emit
    /// as text. Its generated expression runs only on failure, although its emission
    /// and helper requests happen unconditionally during compilation.
    fn assertion(
        &mut self,
        out: &mut String,
        cond: &HirExpression,
        message: Option<&HirExpression>,
    ) -> Result<(), CodegenError> {
        let test = self.condition(cond)?;
        let failure_text = match message {
            Some(message) => {
                let message = self.expr(message)?;
                if message.value != Value::Text {
                    return Err(unsupported("assertion message that is not text"));
                }
                message.text
            }
            None => self.text_literal("assertion failed")?,
        };
        self.support.need(Helper::Trap);
        self.line(out, &format!("if (!{test}) {{"));
        self.depth += 1;
        self.line(out, &format!("faber_abort_dynamic({failure_text});"));
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Emit one increment/decrement step for a registered integer local path.
    ///
    /// Bare/sized integers use exact arithmetic and checked storage; modular and
    /// saturating words use wide arithmetic followed by their own store policy.
    /// Other places and noninteger classes are refused instead of using C `++`.
    /// The place comes from `local_place`, so a scalar reference parameter and a captured
    /// binding's arena cell are written through their pointer; unlike `assign`, this path
    /// does not check mutability itself.
    fn inc_dec(
        &mut self,
        out: &mut String,
        inc_dec: &radix_hir::HirIncDec,
    ) -> Result<(), CodegenError> {
        if let HirExpressionKind::Field(base, name) = &inc_dec.target.kind {
            return self.inc_dec_field(out, base, *name, inc_dec.op);
        }
        let HirExpressionKind::Path(def_id) = &inc_dec.target.kind else {
            return Err(not_yet(
                "increment or decrement of a place that is not a local",
            ));
        };
        let Some((name, class)) = self.local_place(*def_id) else {
            return Err(not_yet(
                "increment or decrement of a name that is not a local",
            ));
        };
        let Ok(written) = self.names.resolve_def(*def_id) else {
            return Err(unsupported("increment of a name the catalog does not hold"));
        };
        let inc = inc_dec.op == radix_hir::HirIncDecOp::Inc;
        match class {
            Ty::Int => {
                let (helper, call) = if inc {
                    (Helper::Add, "faber_add")
                } else {
                    (Helper::Sub, "faber_sub")
                };
                self.support.need(helper);
                self.support.need(Helper::StoreI64);
                let at = self.text_literal(&format!("assignment to `{written}`"))?;
                self.line(
                    out,
                    &format!("{name} = faber_store_i64({call}({name}, 1), {at});"),
                );
            }
            Ty::Sized(width) => {
                let call = if inc { "faber_add" } else { "faber_sub" };
                self.support.need(Helper::SizedStore);
                let at = self.text_literal(&format!("assignment to `{written}`"))?;
                self.line(
                    out,
                    &format!(
                        "{name} = faber_store_{}({call}({name}, 1), {at});",
                        width.marker()
                    ),
                );
            }
            Ty::Modular(width) | Ty::Saturating(width) => {
                self.support.need(Helper::Wide);
                self.support.need_ints();
                let call = if inc {
                    "faber_add_wide"
                } else {
                    "faber_sub_wide"
                };
                let kind = if matches!(class, Ty::Modular(_)) {
                    "wrapping"
                } else {
                    "saturating"
                };
                self.line(
                    out,
                    &format!(
                        "{name} = faber_store_{kind}_{}({call}({name}, 1));",
                        width.marker()
                    ),
                );
            }
            _ => return Err(unsupported("increment or decrement of a non-integer")),
        }
        Ok(())
    }

    /// Increment a mutable integer field on a materialized genus receiver. Binding the receiver
    /// once is required for tensor element reads: each read returns the cell handle that owns the
    /// mutable field, and coordinate expressions must not be evaluated twice.
    fn inc_dec_field(
        &mut self,
        out: &mut String,
        base: &HirExpression,
        name: radix_lexer::Symbol,
        op: radix_hir::HirIncDecOp,
    ) -> Result<(), CodegenError> {
        let mut receiver = self.expr(base)?;
        let field = self.field_of(&receiver, name)?;
        let prelude = self.bind(&mut receiver)?;
        let access = if matches!(receiver.value, Value::Record(_)) {
            format!("({}).{}", receiver.text, field.c_name)
        } else {
            format!("({})->{}", receiver.text, field.c_name)
        };
        let written = self.names.resolve_symbol(name);
        let at = self.text_literal(&format!("assignment to `{written}`"))?;
        let inc = op == radix_hir::HirIncDecOp::Inc;
        let (helper, call, store) = match field.ty {
            Ty::Int => {
                self.support.need(Helper::StoreI64);
                (
                    if inc { Helper::Add } else { Helper::Sub },
                    if inc { "faber_add" } else { "faber_sub" },
                    "faber_store_i64",
                )
            }
            Ty::Sized(width) => {
                self.support.need(Helper::SizedStore);
                (
                    if inc { Helper::Add } else { Helper::Sub },
                    if inc { "faber_add" } else { "faber_sub" },
                    match width {
                        crate::ty::IntWidth::I8 => "faber_store_i8",
                        crate::ty::IntWidth::I16 => "faber_store_i16",
                        crate::ty::IntWidth::I32 => "faber_store_i32",
                        crate::ty::IntWidth::U8 => "faber_store_u8",
                        crate::ty::IntWidth::U16 => "faber_store_u16",
                        crate::ty::IntWidth::U32 => "faber_store_u32",
                        crate::ty::IntWidth::U64 => "faber_store_u64",
                    },
                )
            }
            Ty::Modular(width) | Ty::Saturating(width) => {
                self.support.need(Helper::Wide);
                self.support.need_ints();
                let kind = if matches!(field.ty, Ty::Modular(_)) {
                    "wrapping"
                } else {
                    "saturating"
                };
                let store = format!("faber_store_{kind}_{}", width.marker());
                let call = if inc {
                    "faber_add_wide"
                } else {
                    "faber_sub_wide"
                };
                let expression = format!("{store}({call}({access}, 1))");
                self.line(out, &format!("{prelude}{access} = {expression};"));
                return Ok(());
            }
            _ => return Err(unsupported("increment or decrement of a non-integer field")),
        };
        self.support.need(helper);
        self.line(
            out,
            &format!("{prelude}{access} = {store}({call}({access}, 1), {at});"),
        );
        Ok(())
    }

    /// Emit `de` over collection indices or map keys.
    ///
    /// A list-like source binds its integer index; a map binds the stored key. The
    /// source is evaluated once, and map size changes are trapped just as they are
    /// during value iteration. Collections without a C list/map carrier are refused
    /// instead of being mistaken for ranges or value iteration.
    fn itera_de(
        &mut self,
        out: &mut String,
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        iter: &HirExpression,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        let source = self.expr(iter)?;
        match source.value {
            Value::Map(key, value) => self.itera_de_map(
                out,
                (binding, binding_name),
                &source,
                key,
                value,
                body,
                mutable,
            ),
            Value::List(elem) | Value::Set(elem) => {
                self.itera_de_list(out, (binding, binding_name), &source, elem, body, mutable)
            }
            _ => Err(not_yet(
                "de iteration over a value without a list or map carrier",
            )),
        }
    }

    /// Walk list-backed storage while binding each position, not its element.
    fn itera_de_list(
        &mut self,
        out: &mut String,
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        source: &Operand,
        elem: crate::ty::Elem,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        let Some(kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding_name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        let list = format!("faber_t{}", self.temps);
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        self.need_class(Ty::List(elem));
        self.need_class(Ty::Int);
        self.line(out, "{");
        self.depth += 1;
        self.line(
            out,
            &format!(
                "faber_list_{} *const {list} = {};",
                self.elem_suffix(elem)?,
                source.text
            ),
        );
        self.line(out, &format!("int64_t {index};"));
        self.line(
            out,
            &format!("for ({index} = 0; {index} < {list}->len; {index}++) {{"),
        );
        self.depth += 1;
        self.line(
            out,
            &format!("{} = {index};", self.declare(Ty::Int, &name, mutable)?),
        );
        self.locals.insert(
            binding,
            Local {
                name,
                ty: Ty::Int,
                constant: None,
            },
        );
        // WHY: a mutable binder's C cell is writable, so a closure capturing it
        // must be refused like any other mutable capture, not copied at creation.
        if mutable {
            self.mutable_defs.insert(binding);
        }
        self.loops += 1;
        let result = self.block(out, body);
        self.loops -= 1;
        self.depth -= 1;
        self.line(out, "}");
        self.depth -= 1;
        self.line(out, "}");
        result
    }

    /// Walk map keys while guarding the held key-list length against mutation.
    #[allow(clippy::too_many_arguments)]
    fn itera_de_map(
        &mut self,
        out: &mut String,
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        map: &Operand,
        key: crate::ty::Elem,
        value: crate::ty::Elem,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        let Some(kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding_name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        let source = format!("faber_t{}", self.temps);
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        let class = key.ty();
        self.need_class(Ty::Map(key, value));
        self.need_class(class);
        self.support.need(Helper::Trap);
        let suffix = self.map_suffix(key, value)?;
        let trap = crate::trap::c_trap_lit(
            "map changed size during iteration",
            radix_runtime_contract::trap::TrapKind::ProgramLogic,
        );
        self.line(out, "{");
        self.depth += 1;
        self.line(
            out,
            &format!("faber_map_{suffix} *const {source} = {};", map.text),
        );
        self.line(
            out,
            &format!("const int64_t {source}len = {source}->keys->len;"),
        );
        self.line(out, &format!("int64_t {index};"));
        self.line(
            out,
            &format!("for ({index} = 0; {index} < {source}->keys->len; {index}++) {{"),
        );
        self.depth += 1;
        self.line(
            out,
            &format!("if ({source}->keys->len != {source}len) {{ {trap}; }}"),
        );
        self.line(
            out,
            &format!(
                "{} = {source}->keys->items[{index}];",
                self.declare(class, &name, mutable)?
            ),
        );
        self.locals.insert(
            binding,
            Local {
                name,
                ty: class,
                constant: None,
            },
        );
        if mutable {
            self.mutable_defs.insert(binding);
        }
        self.loops += 1;
        let result = self.block(out, body);
        self.loops -= 1;
        self.depth -= 1;
        self.line(out, "}");
        self.line(
            out,
            &format!("if ({source}->keys->len != {source}len) {{ {trap}; }}"),
        );
        self.depth -= 1;
        self.line(out, "}");
        result
    }

    /// Recover an optional list cell's semantic class from its source type when the
    /// C list family erases a pointer optional to the same genus pointer cell.
    pub(crate) fn list_element_class(
        &self,
        collection_ty: Option<radix_types::TypeId>,
        fallback: Elem,
    ) -> Result<Ty, CodegenError> {
        let Some(collection_ty) = collection_ty else {
            return Ok(fallback.ty());
        };
        let mut raw = self.types.peel_access_marker(collection_ty).1;
        while let Type::Alias(_, inner) = self.types.get(raw) {
            raw = *inner;
        }
        let element = match self.types.get(raw) {
            Type::Array(element)
            | Type::Queue(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => Some(*element),
            _ => None,
        };
        element.map_or_else(
            || Ok(fallback.ty()),
            |element| classify(self.type_view(), element),
        )
    }

    /// Return a direct call to a local generator function, sync or async, if this is that call shape.
    pub(crate) fn local_generator_call(
        &self,
        expr: &HirExpression,
    ) -> Option<(radix_hir::DefId, Vec<radix_hir::HirCallArg>)> {
        let HirExpressionKind::Call(callee, _, args, _) = &expr.kind else {
            return None;
        };
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return None;
        };
        self.functions
            .get(def_id)
            .is_some_and(|function| function.generator)
            .then_some((*def_id, args.clone()))
    }

    /// Emit a stack-owned generator frame and advance it once per iteration.
    #[allow(clippy::too_many_arguments)]
    fn itera_generator(
        &mut self,
        out: &mut String,
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        def_id: radix_hir::DefId,
        args: &[radix_hir::HirCallArg],
        body: &HirBlock,
        mutable: bool,
        coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    ) -> Result<(), CodegenError> {
        if !coordinates.is_empty() {
            return Err(not_yet("generator iteration with coordinates"));
        }
        self.called.insert(def_id);
        let function = self
            .functions
            .get(&def_id)
            .ok_or_else(|| unsupported("generator without a collected signature"))?;
        let frame_type = format!("{}_frame", function.name);
        let resume = format!("{}_resume", function.name);
        let element = function
            .ret
            .ok_or_else(|| unsupported("generator without an element class"))?;
        let element_type = self.c_type(element)?;
        let Some(kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding_name);
        let binder = self.scope.claim(&prefixed_binding_name(kind, raw));
        let serial = self.temps;
        self.temps += 1;
        if self.frame.is_some() {
            // The inner frame, its output cell, and the binder are fields of the enclosing
            // frame: a resume lands on a case label inside the loop, so no C local may carry
            // them. The inner initializer runs once, before the first resume.
            if let Some(outer) = &mut self.frame {
                outer.embeds.push(frame_type.clone());
            }
            let inner = self.hold_c_type(&frame_type, &format!("faber_k{serial}"));
            let output = self.hold(element, &format!("faber_o{serial}"), true)?;
            let binder = self.hold(element, &binder, mutable)?;
            let init = self.generator_init_call(def_id, args, &inner)?;
            self.line(out, &format!("{};", init.text));
            self.line(out, "for (;;) {");
            self.depth += 1;
            let callee_takes_arena = self
                .functions
                .get(&def_id)
                .is_some_and(|function| function.takes_arena);
            let arena = if callee_takes_arena { "faber_a, " } else { "" };
            self.line(
                out,
                &format!("if (!{resume}({arena}&{inner}, &{output})) break;"),
            );
            self.line(out, &format!("{binder} = {output};"));
            self.locals.insert(
                binding,
                Local {
                    name: binder,
                    ty: element,
                    constant: None,
                },
            );
            if mutable {
                self.mutable_defs.insert(binding);
            }
            self.loops += 1;
            let result = self.block(out, body);
            self.loops -= 1;
            result?;
            self.depth -= 1;
            self.line(out, "}");
            return Ok(());
        }
        let frame = format!("faber_frame{serial}");
        let output = format!("faber_out{serial}");
        self.line(out, "{");
        self.depth += 1;
        self.line(out, &format!("{frame_type} {frame} = {{0}};"));
        self.line(out, &format!("{element_type} {output};"));
        let init = self.generator_init_call(def_id, args, &frame)?;
        self.line(out, &format!("{};", init.text));
        self.line(out, "for (;;) {");
        self.depth += 1;
        let callee_takes_arena = self
            .functions
            .get(&def_id)
            .is_some_and(|function| function.takes_arena);
        let arena = if callee_takes_arena { "faber_a, " } else { "" };
        self.line(
            out,
            &format!("if (!{resume}({arena}&{frame}, &{output})) break;"),
        );
        let declaration = self.declare(element, &binder, mutable)?;
        self.line(out, &format!("{declaration} = {output};"));
        self.locals.insert(
            binding,
            Local {
                name: binder.clone(),
                ty: element,
                constant: None,
            },
        );
        if mutable {
            self.mutable_defs.insert(binding);
        }
        self.loops += 1;
        let result = self.block(out, body);
        self.loops -= 1;
        result?;
        self.depth -= 1;
        self.line(out, "}");
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Emit a single-source list walk, or delegate map iteration before list checks.
    ///
    /// The source is held once; an optional coordinate binds the current list index.
    /// A mutable binder makes the per-iteration C cell writable, not a reference to
    /// the source element. Pointer-valued elements still alias their objects: no
    /// deep copy is performed. This emitter rereads list length each turn without
    /// a size-change guard. Upstream `loop_collection_shape_change` rejects known
    /// mutations on named iteration roots, not all alias-mediated mutations.
    fn itera(
        &mut self,
        out: &mut String,
        coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        iter: &HirExpression,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        if let Some((def_id, args)) = self.local_generator_call(iter) {
            return self.itera_generator(
                out,
                (binding, binding_name),
                def_id,
                &args,
                body,
                mutable,
                coordinates,
            );
        }
        let list = self.expr(iter)?;
        if let Value::Tensor(elem) = list.value {
            return self.itera_tensor(
                out,
                coordinates,
                (binding, binding_name),
                (iter, &list, elem),
                body,
                mutable,
            );
        }
        if coordinates.len() > 1 {
            return Err(not_yet("collection iteration with several coordinates"));
        }
        if let Value::Map(k, v) = list.value {
            return self.itera_map(
                out,
                coordinates.first().copied(),
                (binding, binding_name),
                &list,
                k,
                v,
                body,
                mutable,
            );
        }
        if let Value::Text = list.value {
            return self.itera_text(
                out,
                coordinates,
                (binding, binding_name),
                &list,
                body,
                mutable,
            );
        }
        let Value::List(elem) = list.value else {
            return Err(not_yet("iteration over a value that is not a list or text"));
        };
        if matches!(elem, crate::ty::Elem::Tensor(_)) {
            return Err(not_yet("iteration over a list of tensors"));
        }
        let Some(kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding_name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        let (source, index) = (
            format!("faber_t{}", self.temps),
            format!("faber_i{}", self.temps),
        );
        self.temps += 1;
        let class = self.list_element_class(iter.ty, elem)?;
        self.need_class(class);
        self.line(out, "{");
        self.depth += 1;
        self.line(
            out,
            &format!(
                "faber_list_{} *const {source} = {};",
                self.elem_suffix(elem)?,
                list.text
            ),
        );
        self.line(out, &format!("int64_t {index};"));
        self.line(
            out,
            &format!("for ({index} = 0; {index} < {source}->len; {index}++) {{"),
        );
        self.depth += 1;
        self.line(
            out,
            &format!(
                "{} = {source}->items[{index}];",
                self.declare(class, &name, mutable)?
            ),
        );
        if mutable {
            self.mutable_defs.insert(binding);
        }
        if let Some((position, position_name)) = coordinates.first().copied() {
            let Some(position_kind) = self.names.binding_kind(position) else {
                return Err(unsupported(
                    "loop coordinate the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(position_name);
            let c_name = self.scope.claim(&prefixed_binding_name(position_kind, raw));
            let declaration = self.declare(Ty::Int, &c_name, false)?;
            self.line(out, &format!("{declaration} = {index};"));
            self.locals.insert(
                position,
                Local {
                    name: c_name,
                    ty: Ty::Int,
                    constant: None,
                },
            );
        }
        self.depth -= 1;
        self.locals.insert(
            binding,
            Local {
                name,
                ty: class,
                constant: None,
            },
        );
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        self.line(out, "}");
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Walk Unicode scalar values in counted UTF-8 text. The runtime decoder advances by a
    /// complete UTF-8 sequence and yields one 32-bit scalar for each iteration.
    fn itera_text(
        &mut self,
        out: &mut String,
        coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        text: &Operand,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        if coordinates.len() > 1 {
            return Err(not_yet("text iteration with several coordinates"));
        }
        let Some(kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding_name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        self.need_class(Ty::Char);
        let source = format!("faber_t{}", self.temps);
        let cursor = format!("faber_p{}", self.temps);
        let character = format!("faber_c{}", self.temps);
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        self.line(out, "{");
        self.depth += 1;
        self.line(out, &format!("const char *const {source} = {};", text.text));
        self.line(out, &format!("const char *{cursor} = {source};"));
        if coordinates.is_empty() {
            self.line(out, &format!("for (; *{cursor} != '\\0';) {{"));
        } else {
            self.line(out, &format!("int64_t {index} = 0;"));
            self.line(out, &format!("for (; *{cursor} != '\\0'; {index}++) {{"));
        }
        self.depth += 1;
        self.line(
            out,
            &format!("uint32_t {character} = faber_text_next(&{cursor});"),
        );
        self.line(
            out,
            &format!("{} = {character};", self.declare(Ty::Char, &name, mutable)?),
        );
        if let Some((coordinate, coordinate_name)) = coordinates.first().copied() {
            let Some(coordinate_kind) = self.names.binding_kind(coordinate) else {
                return Err(unsupported(
                    "loop coordinate the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(coordinate_name);
            let coordinate_c = self
                .scope
                .claim(&prefixed_binding_name(coordinate_kind, raw));
            let declaration = self.declare(Ty::Int, &coordinate_c, false)?;
            self.line(out, &format!("{declaration} = {index};"));
            self.locals.insert(
                coordinate,
                Local {
                    name: coordinate_c,
                    ty: Ty::Int,
                    constant: None,
                },
            );
        }
        self.locals.insert(
            binding,
            Local {
                name,
                ty: Ty::Char,
                constant: None,
            },
        );
        if mutable {
            self.mutable_defs.insert(binding);
        }
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        self.depth -= 1;
        self.line(out, "}");
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Walk tensor elements in row-major order. Tensor coordinates, when present, bind one
    /// integer per axis; without them only rank-one tensors are admitted by the analyzer.
    fn itera_tensor(
        &mut self,
        out: &mut String,
        coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        source: (&HirExpression, &Operand, crate::ty::TensorElem),
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        let (iter, tensor, elem) = source;
        let Some(iter_ty) = iter.ty else {
            return Err(unsupported(
                "tensor iteration without a resolved source type",
            ));
        };
        let Some(rank) = crate::tensor::tensor_shape_rank(self.types, iter_ty) else {
            return Err(unsupported("tensor iteration with an unresolved rank"));
        };
        if (coordinates.is_empty() && rank != 1)
            || (!coordinates.is_empty() && coordinates.len() != rank)
        {
            return Err(unsupported("tensor iteration coordinate count mismatch"));
        }
        let Some(binding_kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding_name);
        let item_name = self.scope.claim(&prefixed_binding_name(binding_kind, raw));
        let class = elem.ty();
        self.need_class(class);
        self.support.need(Helper::Tensor(elem.family()));
        let source = format!("faber_t{}", self.temps);
        let flat = format!("faber_i{}", self.temps);
        self.temps += 1;
        let mut coordinate_locals = Vec::with_capacity(coordinates.len());
        for (axis, (def_id, symbol)) in coordinates.iter().enumerate() {
            let Some(kind) = self.names.binding_kind(*def_id) else {
                return Err(unsupported(
                    "loop coordinate the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(*symbol);
            let name = self.scope.claim(&prefixed_binding_name(kind, raw));
            coordinate_locals.push((*def_id, axis, name));
        }

        self.line(out, "{");
        self.depth += 1;
        self.line(
            out,
            &format!("faber_tensor_{} {source} = {};", elem.marker(), tensor.text),
        );
        self.line(out, &format!("int64_t {flat};"));
        self.line(
            out,
            &format!(
                "for ({flat} = 0; {flat} < faber_tensor_{}_length({source}); {flat}++) {{",
                elem.marker()
            ),
        );
        self.depth += 1;
        self.line(
            out,
            &format!(
                "{} = faber_tensor_{}_flat_at({source}, {flat});",
                self.declare(class, &item_name, mutable)?,
                elem.marker()
            ),
        );
        for (def_id, axis, name) in &coordinate_locals {
            let mut stride = "INT64_C(1)".to_owned();
            for trailing in ((*axis + 1)..rank).rev() {
                stride = format!("({stride} * {source}.storage->shape[{trailing}])");
            }
            let declaration = self.declare(Ty::Int, name, false)?;
            self.line(
                out,
                &format!(
                    "{declaration} = (({flat} / {stride}) % {source}.storage->shape[{axis}]);"
                ),
            );
            self.locals.insert(
                *def_id,
                Local {
                    name: name.clone(),
                    ty: Ty::Int,
                    constant: None,
                },
            );
        }
        self.locals.insert(
            binding,
            Local {
                name: item_name,
                ty: class,
                constant: None,
            },
        );
        if mutable {
            self.mutable_defs.insert(binding);
        }
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        self.depth -= 1;
        self.line(out, "}");
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Walk a map's parallel value/key lists after holding the map operand once.
    ///
    /// The element binder reads the value; `coordinate == None` simply omits the
    /// key binding. Requires `k`/`v` to match the already-lowered, nonoptional map.
    /// The original key count is checked at each iteration and after the loop so
    /// observed size changes trap, including on the last pass reaching the post-loop
    /// check. This is a length check, not a mutation version: equal-size edits are
    /// invisible, and returns/error transfers can bypass the final check. Binders
    /// copy the current cells; making them mutable does not write through the map.
    #[allow(clippy::too_many_arguments)]
    fn itera_map(
        &mut self,
        out: &mut String,
        coordinate: Option<(radix_hir::DefId, radix_lexer::Symbol)>,
        (binding, binding_name): (radix_hir::DefId, radix_lexer::Symbol),
        map: &Operand,
        k: crate::ty::Elem,
        v: crate::ty::Elem,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        let Some(kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding_name);
        let name = self.scope.claim(&prefixed_binding_name(kind, raw));
        let (source, index) = (
            format!("faber_t{}", self.temps),
            format!("faber_i{}", self.temps),
        );
        self.temps += 1;
        let class = v.ty();
        self.need_class(class);
        self.support.need(Helper::List(k, ListOp::New));
        self.support.need(Helper::List(v, ListOp::New));
        let suffix = self.map_suffix(k, v)?;
        self.line(out, "{");
        self.depth += 1;
        self.line(
            out,
            &format!("faber_map_{suffix} *const {source} = {};", map.text),
        );
        self.line(
            out,
            &format!("const int64_t {source}len = {source}->keys->len;"),
        );
        self.line(out, &format!("int64_t {index};"));
        self.line(
            out,
            &format!("for ({index} = 0; {index} < {source}->keys->len; {index}++) {{"),
        );
        self.depth += 1;
        self.line(
            out,
            &format!(
                "if ({source}->keys->len != {source}len) {{ {trap}; }}",
                trap = crate::trap::c_trap_lit(
                    "map changed size during iteration",
                    radix_runtime_contract::trap::TrapKind::ProgramLogic,
                ),
            ),
        );
        self.line(
            out,
            &format!(
                "{} = {source}->values->items[{index}];",
                self.declare(class, &name, mutable)?
            ),
        );
        if mutable {
            self.mutable_defs.insert(binding);
        }
        if let Some((position, position_name)) = coordinate {
            let Some(position_kind) = self.names.binding_kind(position) else {
                return Err(unsupported(
                    "loop coordinate the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(position_name);
            let c_name = self.scope.claim(&prefixed_binding_name(position_kind, raw));
            let declaration = self.declare(k.ty(), &c_name, false)?;
            self.line(
                out,
                &format!("{declaration} = {source}->keys->items[{index}];"),
            );
            self.locals.insert(
                position,
                Local {
                    name: c_name,
                    ty: k.ty(),
                    constant: None,
                },
            );
        }
        self.depth -= 1;
        self.locals.insert(
            binding,
            Local {
                name,
                ty: class,
                constant: None,
            },
        );
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        self.line(out, "}");
        self.line(
            out,
            &format!(
                "if ({source}->keys->len != {source}len) {{ {trap}; }}",
                trap = crate::trap::c_trap_lit(
                    "map changed size during iteration",
                    radix_runtime_contract::trap::TrapKind::ProgramLogic,
                ),
            ),
        );
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Emit aligned list iteration with one held source per binder.
    ///
    /// Requires at least two sources with equal binder count and at most one shared
    /// index coordinate. A range-bearing head (authored interval or range-typed
    /// source) routes to the aligned range walk, which holds every bound and step
    /// once in source order, validates each step before emptiness, and traps on
    /// unequal lengths before the body; list companions bind at their own element
    /// class. A list-only head keeps the list walk below: lengths are compared only
    /// after every source entry is evaluated. Shape stability remains an upstream
    /// obligation.
    fn lockstep(
        &mut self,
        out: &mut String,
        sources: &[HirExpression],
        coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
        bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        if sources.len() < 2 || sources.len() != bindings.len() {
            return Err(unsupported(
                "lockstep iteration without at least two sources, one per binder",
            ));
        }
        if coordinates.len() > 1 {
            return Err(unsupported("lockstep iteration with several coordinates"));
        }
        // A range-bearing head takes the aligned range walk; the scan is complete
        // before any source is evaluated, so a mixed head is not split between
        // the two walks.
        let mut range_led = false;
        for source in sources {
            if matches!(source.kind, HirExpressionKind::Range { .. })
                || source
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                    == Some(Ty::Range)
            {
                range_led = true;
            }
        }
        if range_led {
            return self.range_lockstep_stmt(out, sources, coordinates, bindings, body, mutable);
        }
        let coordinate = coordinates.first();
        self.support.need(Helper::Trap);
        self.support.need(Helper::Types);
        self.support.need_bool();
        self.line(out, "{");
        self.depth += 1;
        let mut held = Vec::with_capacity(sources.len());
        let mut lengths = Vec::with_capacity(sources.len());
        for source in sources {
            let length = format!("faber_t{}", self.temps);
            self.temps += 1;
            let value = self.expr(source)?;
            let Value::List(elem) = value.value else {
                return Err(not_yet("lockstep source that is not a list"));
            };
            let class = self.list_element_class(source.ty, elem)?;
            let name = format!("faber_t{}", self.temps);
            self.temps += 1;
            self.line(
                out,
                &format!(
                    "faber_list_{} *const {name} = {};",
                    self.elem_suffix(elem)?,
                    value.text
                ),
            );
            held.push((name, class));
            lengths.push(length);
        }
        // A later source expression may mutate an earlier list. Read every length
        // only after all source entries have been evaluated.
        for ((name, _), length) in held.iter().zip(&lengths) {
            self.line(out, &format!("const faber_i128 {length} = {name}->len;"));
        }
        for length in &lengths[1..] {
            self.line(
                out,
                &format!(
                    "if ({length} != {}) {{ {}; }}",
                    lengths[0],
                    crate::trap::c_abort_lit(
                        "iteration sources must have equal length",
                        radix_runtime_contract::trap::TrapKind::ProgramLogic
                    ),
                ),
            );
        }
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        let (first, _) = &held[0];
        self.line(
            out,
            &format!("for (faber_i128 {index} = 0; {index} < {first}->len; {index}++) {{"),
        );
        self.depth += 1;
        for ((name, class), (binding, binding_name)) in held.iter().zip(bindings) {
            let Some(kind) = self.names.binding_kind(*binding) else {
                return Err(unsupported(
                    "loop binding the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(*binding_name);
            let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
            self.need_class(*class);
            let declaration = self.declare(*class, &c_name, mutable)?;
            self.line(out, &format!("{declaration} = {name}->items[{index}];"));
            self.locals.insert(
                *binding,
                Local {
                    name: c_name,
                    ty: *class,
                    constant: None,
                },
            );
            if mutable {
                self.mutable_defs.insert(*binding);
            }
        }
        if let Some((position, position_name)) = coordinate {
            let Some(kind) = self.names.binding_kind(*position) else {
                return Err(unsupported(
                    "loop coordinate the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(*position_name);
            let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
            let declaration = self.declare(Ty::Int, &c_name, false)?;
            self.support.need(Helper::StoreI64);
            self.line(
                out,
                &format!("{declaration} = faber_store_i64({index}, \"loop coordinate\");"),
            );
            self.locals.insert(
                *position,
                Local {
                    name: c_name,
                    ty: Ty::Int,
                    constant: None,
                },
            );
        }
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        self.line(out, "}");
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Emit a truth operand whose text already carries its condition parentheses.
    ///
    /// Refuses other carriers rather than relying on C's implicit truth conversion.
    fn condition(&mut self, cond: &HirExpression) -> Result<String, CodegenError> {
        let value = self.expr(cond)?;
        if value.value != Value::Truth {
            return Err(unsupported("condition that is not a boolean"));
        }
        Ok(value.text)
    }

    /// Emit ordered guard clauses at this statement's position in the enclosing block.
    ///
    /// Each condition must be truth-valued; any early exit is emitted by its clause
    /// body, not synthesized here. Empty clauses emit nothing. This routine does not
    /// enforce that a guard precedes ordinary statements or that a clause exits.
    fn custodi(&mut self, out: &mut String, custodi: &HirGuard) -> Result<(), CodegenError> {
        for clause in &custodi.clauses {
            let test = self.condition(&clause.cond)?;
            self.line(out, &format!("if {test} {{"));
            self.block(out, &clause.body)?;
            self.line(out, "}");
        }
        Ok(())
    }

    /// Emit a statement conditional, flattening tail-only nested else-if blocks.
    ///
    /// `None` means no else branch. Only the exact no-statements, conditional-tail
    /// shape is flattened, so preceding effects in an else block are never dropped.
    fn si(
        &mut self,
        out: &mut String,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
    ) -> Result<(), CodegenError> {
        let test = self.condition(cond)?;
        self.line(out, &format!("if {test} {{"));
        self.conditional_arm(out, then_block, then_catch)?;
        let mut otherwise = else_block;
        // Flattening is safe only for a tail-only conditional: statements in
        // the else block would have to run before testing the nested condition.
        while let Some(block) = otherwise {
            let chained = match (block.statements.is_empty(), block.expr.as_deref()) {
                (
                    true,
                    Some(HirExpression {
                        kind:
                            HirExpressionKind::If {
                                cond,
                                then_block,
                                then_catch,
                                else_block,
                            },
                        ..
                    }),
                ) => Some((cond, then_block, then_catch.as_deref(), else_block.as_ref())),
                _ => None,
            };
            if let Some((cond, then_block, then_catch, next)) = chained {
                let test = self.condition(cond)?;
                self.line(out, &format!("}} else if {test} {{"));
                self.conditional_arm(out, then_block, then_catch)?;
                otherwise = next;
            } else {
                self.line(out, "} else {");
                self.block(out, block)?;
                break;
            }
        }
        self.line(out, "}");
        Ok(())
    }

    /// Emit one conditional arm with its own handler when the source attached one.
    ///
    /// The handler is deliberately scoped to the selected arm: a throw in another
    /// arm must continue through that arm's own route rather than this catch.
    fn conditional_arm(
        &mut self,
        out: &mut String,
        body: &HirBlock,
        catch: Option<&HirCatch>,
    ) -> Result<(), CodegenError> {
        match catch {
            Some(catch) => self.handled(out, body, catch),
            None => self.block(out, body),
        }
    }

    /// Emit a pretest loop with its condition expression in the C `while` header.
    ///
    /// The generated test executes on every turn, although it is emitted once.
    /// Installing loop depth lets jumps in the body resolve to this loop.
    fn dum(
        &mut self,
        out: &mut String,
        cond: &HirExpression,
        body: &HirBlock,
    ) -> Result<(), CodegenError> {
        let test = self.condition(cond)?;
        self.line(out, &format!("while {test} {{"));
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Assign a local, field, or indexed list/map place through its storage path.
    ///
    /// Fields and indices delegate their evaluation/store ordering to the aggregate
    /// emitter. A local value is settled and its carrier checked before assignment;
    /// scalar reference parameters store through the caller's pointer. Mutability
    /// and definite-assignment legality are upstream semantic obligations.
    fn assign(
        &mut self,
        out: &mut String,
        place: &HirExpression,
        value: &HirExpression,
    ) -> Result<(), CodegenError> {
        if let HirExpressionKind::Field(base, name) = &place.kind {
            let line = self.field_write(base, *name, value)?;
            self.line(out, &line);
            return Ok(());
        }
        if let HirExpressionKind::Index(base, index) = &place.kind {
            if let Some(Ty::Tensor(elem)) = base
                .ty
                .map(|ty| classify(self.type_view(), ty))
                .transpose()?
            {
                let line = self.tensor_index_write(base, index, value, elem)?;
                self.line(out, &line);
                return Ok(());
            }
            if let Some(Ty::Vector(element, width)) = base
                .ty
                .map(|ty| classify(self.type_view(), ty))
                .transpose()?
            {
                let line = self.vector_write(base, index, value, element, width)?;
                self.line(out, &line);
                return Ok(());
            }
            let line = match crate::map::map_class(self.types, base.ty) {
                Some((k, v)) => self.map_write(base, index, value, k, v)?,
                None => self.list_write(base, index, value)?,
            };
            self.line(out, &line);
            return Ok(());
        }
        let HirExpressionKind::Path(def_id) = &place.kind else {
            return Err(not_yet("assignment to a place that is not a local"));
        };
        let Some((name, class)) = self.local_place(*def_id) else {
            return Err(not_yet("assignment to a name that is not a local"));
        };
        // An inferred wide binding's assignment conversion was typed as `int`
        // before this backend selected its wider carrier. Do not narrow it there.
        let value = if class == Ty::WideInt {
            if let HirExpressionKind::Conversion {
                source,
                implicit: Some(site),
                route: None,
                recovery: None,
                ..
            } = &value.kind
                && site.kind == radix_hir::HirStoreKind::Assignment
            {
                self.store_source(source, class)?
            } else {
                self.store_source(value, class)?
            }
        } else {
            self.expr(value)?
        };
        let value = self.store_value(value, class)?;
        // `local_place` already dereferences a `ref`/`mut` scalar parameter or a
        // captured binding's arena cell, so the store goes to the caller's cell.
        self.line(out, &format!("{name} = {};", value.text));
        Ok(())
    }

    /// Convert to a resolved local target type, then settle and store once.
    ///
    /// Conversion parameters and optional recovery are delegated to `conversion`;
    /// `None` supplies no recovery expression. Only local paths are accepted here,
    /// with scalar reference parameters written through their caller-owned cell.
    fn conversion_statement(
        &mut self,
        out: &mut String,
        target: &HirExpression,
        source: &HirExpression,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<(), CodegenError> {
        let Some(ty) = target.ty else {
            return Err(unsupported("conversion assignment without a target type"));
        };
        let value = self.conversion(source, ty, params, recovery)?;
        let HirExpressionKind::Path(def_id) = &target.kind else {
            return Err(not_yet(
                "conversion assignment to a place that is not a local",
            ));
        };
        let Some((name, class)) = self.local_place(*def_id) else {
            return Err(not_yet("assignment to a name that is not a local"));
        };
        let value = self.settle(value, class)?;
        if value.value != Value::from(class) {
            return Err(unsupported("value stored without a store check"));
        }
        self.line(out, &format!("{name} = {};", value.text));
        Ok(())
    }

    /// Choose joined-line or per-argument printing using `print_joins`.
    ///
    /// Every line is newline-terminated, including an empty argument list. The
    /// concrete stream, formatting, and sequencing are owned by `print_line`.
    fn print(
        &mut self,
        out: &mut String,
        kind: HirOutputKind,
        args: &[HirExpression],
    ) -> Result<(), CodegenError> {
        if self.print_joins(args) {
            return self.print_line(out, kind, args);
        }
        // Aggregate-aware print grouping is observable: falling back to one
        // line per argument must not be replaced with unconditional space joining.
        for arg in args {
            self.print_line(out, kind, std::slice::from_ref(arg))?;
        }
        Ok(())
    }

    /// Apply the current joined-line policy without emitting any expressions.
    ///
    /// Zero/one argument joins; a literal string first also joins up to three total
    /// arguments. Otherwise every analyzed type must satisfy `argument_joins`.
    /// Missing or unclassifiable types select per-argument printing, not success.
    fn print_joins(&self, args: &[HirExpression]) -> bool {
        if args.len() <= 1 {
            return true;
        }
        let literal_first = matches!(
            args[0].kind,
            HirExpressionKind::Literal(radix_hir::HirLiteral::String(_))
        );
        if literal_first && args.len() <= 3 {
            return true;
        }
        args.iter()
            .all(|arg| arg.ty.is_some_and(|ty| self.argument_joins(ty)))
    }

    /// Test type eligibility for grouping, not whether display emission will succeed.
    ///
    /// Alias chains are followed. ASCII/bounded text, genus/enum cells, and optional
    /// genera disable grouping; other classifiable cells enable it, even if their
    /// display is later rejected (for example maps and function values).
    fn argument_joins(&self, ty: radix_types::TypeId) -> bool {
        match self.types.get(ty) {
            radix_types::Type::Alias(_, inner) => self.argument_joins(*inner),
            radix_types::Type::Primitive(radix_types::Primitive::Ascii)
            | radix_types::Type::BoundedAscii { .. }
            | radix_types::Type::BoundedString { .. } => false,
            _ => classify(self.type_view(), ty).is_ok_and(|class| {
                !matches!(class, Ty::Class(_) | Ty::Opt(crate::ty::Inner::Class(_)))
            }),
        }
    }

    /// Emit one space-separated, newline-terminated C print call for `args`.
    ///
    /// The format is compiler-controlled: text always uses `%s`, so user percent
    /// signs never become format directives. Exact integers and floats use scoped
    /// conversion buffers; aggregate rendering may request arena helpers. Source
    /// calls are sequenced before the call because C argument order is unspecified.
    /// `Vide`/`Mone` select stderr and `Nota`/`Scribe` select stdout. Void/function
    /// results and maps are rejected; other display failures propagate.
    fn print_line(
        &mut self,
        out: &mut String,
        kind: HirOutputKind,
        args: &[HirExpression],
    ) -> Result<(), CodegenError> {
        if args.iter().any(|arg| {
            arg.ty
                .is_some_and(|ty| crate::ty::instans_precision(self.types, ty).is_some())
        }) {
            return Err(not_yet("printing an instant"));
        }
        let mut operands = Vec::with_capacity(args.len());
        for arg in args {
            match self.collect_generator_call(arg)? {
                Some(collected) => operands.push(collected),
                None => operands.push(self.checked_expr(arg)?),
            }
        }
        let prelude = self.sequence(&mut operands)?;
        let use_stream = self.current_is_static_body()
            && operands.iter().any(|operand| {
                matches!(
                    operand.value,
                    Value::List(_)
                        | Value::Set(_)
                        | Value::Class(_)
                        | Value::Opt(_)
                        | Value::Tensor(_)
                )
            });
        let tokens = self.names.display_tokens().clone();
        let (yes, no) = (
            self.text_literal(&tokens.true_)?,
            self.text_literal(&tokens.false_)?,
        );
        if use_stream {
            self.support.need_stdio();
            let stream = match kind {
                HirOutputKind::Debug | HirOutputKind::Warn => "stderr",
                HirOutputKind::Print | HirOutputKind::Write => "stdout",
            };
            let mut stmts = Vec::new();
            for (index, (arg, value)) in args.iter().zip(operands).enumerate() {
                if index > 0 {
                    stmts.push(format!("fputc(' ', {stream});"));
                }
                let bits_width = arg
                    .ty
                    .and_then(|ty| classify(self.type_view(), ty).ok())
                    .and_then(|class| {
                        if let Ty::Bits(width) = class {
                            Some(width)
                        } else {
                            None
                        }
                    });
                let char_value = arg
                    .ty
                    .and_then(|ty| classify(self.type_view(), ty).ok())
                    .is_some_and(|class| class == Ty::Char);
                if let Some(width) = bits_width {
                    self.support.need_ints();
                    let spec = bits_display_spec(width);
                    stmts.push(format!(
                        "fprintf({stream}, \"{spec}\", ({}){});",
                        int_width_of_bits(width).c_type(),
                        value.text
                    ));
                } else if char_value {
                    self.support.need(Helper::Text);
                    stmts.push(format!(
                        "fputs(faber_char_text_into((uint32_t)({}), (char[5]){{0}}), {stream});",
                        value.text
                    ));
                } else {
                    match value.value {
                        Value::List(elem) | Value::Set(elem) => {
                            let as_float = elem == Elem::Float32
                                && matches!(&arg.kind, HirExpressionKind::Binary(..));
                            let call = self.fprint_list(stream, &value.text, elem, as_float)?;
                            stmts.push(format!("{call};"));
                        }
                        Value::Class(def_id) => {
                            let call = self.fprint_genus(stream, &value.text, def_id)?;
                            stmts.push(format!("{call};"));
                        }
                        Value::Opt(crate::ty::Inner::Bits(_)) => {
                            return Err(not_yet("display of an optional raw-bits value"));
                        }
                        Value::Opt(crate::ty::Inner::Text) => {
                            let temp = format!("faber_p{}", self.temps);
                            self.temps += 1;
                            let none = self.text_literal(&tokens.none)?;
                            stmts.push(format!(
                                "{{ faber_text {temp} = {}; fputs({temp} == NULL ? {none} : {temp}, {stream}); }}",
                                value.text
                            ));
                        }
                        Value::Opt(inner) => {
                            let temp = format!("faber_p{}", self.temps);
                            self.temps += 1;
                            let c_type = self.c_type(Ty::Opt(inner))?;
                            let body = self.fprint_field(stream, &temp, Ty::Opt(inner))?;
                            stmts.push(format!("{{ {c_type} {temp} = {}; {body} }}", value.text));
                        }
                        Value::Int => {
                            self.support.need_ints();
                            stmts.push(format!("fprintf({stream}, \"%\" PRId64, {});", value.text));
                        }
                        Value::Exact => {
                            self.support.need(Helper::Text);
                            stmts.push(format!(
                                "fputs(faber_i128_text({}, (char[41]){{0}}), {stream});",
                                value.text
                            ));
                        }
                        Value::Text => {
                            stmts.push(format!("fputs({}, {stream});", value.text));
                        }
                        Value::Truth => {
                            stmts
                                .push(format!("fputs(({} ? {yes} : {no}), {stream});", value.text));
                        }
                        Value::Float => {
                            self.support.need(Helper::Float);
                            stmts.push(format!(
                                "fputs(faber_f64_text({}, (char[FABER_F64_TEXT]){{0}}), {stream});",
                                value.text
                            ));
                        }
                        Value::Float32 => {
                            self.support.need(Helper::Float);
                            stmts.push(format!(
                                "fputs(faber_f32_text({}, (char[FABER_F32_TEXT]){{0}}), {stream});",
                                value.text
                            ));
                        }
                        Value::Decimal => {
                            self.support.need(Helper::Decimal);
                            stmts.push(format!(
                                "fputs(faber_dec_text_into({}, (char[48]){{0}}), {stream});",
                                value.text
                            ));
                        }
                        Value::Vector(element, width) => {
                            let shown = self.vector_show(&value, element, width)?;
                            stmts.push(format!("fputs({shown}, {stream});"));
                        }
                        Value::Matrix(element, rows, columns) => {
                            let shown = self.matrix_show(&value, element, rows, columns);
                            stmts.push(format!("fputs({shown}, {stream});"));
                        }
                        Value::Tensor(element) => {
                            match element {
                                crate::ty::TensorElem::Opt => {
                                    return Err(not_yet(crate::list::DISPLAY_OPTIONAL_LIST));
                                }
                                crate::ty::TensorElem::Class(_) => {
                                    return Err(not_yet(crate::list::DISPLAY_CLASS_LIST));
                                }
                                _ => {}
                            }
                            let ty = arg.ty.ok_or_else(|| {
                                not_yet("showing a tensor without a resolved shape")
                            })?;
                            let marker = element.marker();
                            let name = format!("faber_print_tensor{}", self.temps);
                            self.temps += 1;
                            let read = format!("faber_tensor_{marker}_flat_at({name}, faber_i)");
                            let print = self.fprint_field(stream, &read, element.ty())?;
                            let rank_zero =
                                crate::tensor::tensor_shape_rank(self.types, ty) == Some(0);
                            let length = if rank_zero {
                                "0".to_owned()
                            } else {
                                format!("faber_tensor_{marker}_length({name})")
                            };
                            let release =
                                if crate::tensor::is_fresh_tensor(arg, self.names, self.types) {
                                    format!("faber_tensor_{marker}_release(&{name});")
                                } else {
                                    String::new()
                                };
                            stmts.push(format!("{{ faber_tensor_{marker} {name} = {}; fputc('[', {stream}); for (int64_t faber_i = 0; faber_i < {length}; ++faber_i) {{ if (faber_i) fputs(\", \", {stream}); {print} }} fputc(']', {stream}); {release} }}", value.text));
                        }
                        Value::None => {
                            let none = self.text_literal(&tokens.none)?;
                            stmts.push(format!("fputs({none}, {stream});"));
                        }
                        Value::Regex => {
                            let shown = self.show(&value)?;
                            stmts.push(format!("fputs({shown}, {stream});"));
                        }
                        Value::BigInt => return Err(not_yet("arena-free printing of inf")),
                        Value::Dynamic => return Err(not_yet("arena-free printing of valor")),
                        Value::Map(..) => return Err(not_yet("printing a map")),
                        Value::Match => return Err(not_yet("printing a regex match value")),
                        Value::Record(_) => return Err(not_yet("printing a structural record")),
                        Value::Range => return Err(not_yet("printing a range value")),
                        Value::Func(_) => return Err(not_yet("printing a function value")),
                        Value::Void => return Err(unsupported("printing a call with no result")),
                    }
                }
            }
            stmts.push(format!("fputc('\\n', {stream});"));
            self.line(out, "{");
            self.depth += 1;
            if !prelude.is_empty() {
                self.line(out, prelude.trim_end());
            }
            for stmt in stmts {
                self.line(out, &stmt);
            }
            self.depth -= 1;
            self.line(out, "}");
            return Ok(());
        }
        let mut specs = Vec::with_capacity(operands.len());
        let mut values = Vec::with_capacity(operands.len());
        for (arg, value) in args.iter().zip(operands) {
            // Raw-bits values share an integer carrier with ordinary values,
            // so their source type, not the carrier, selects hexadecimal.
            let bits_width = arg
                .ty
                .and_then(|ty| classify(self.type_view(), ty).ok())
                .and_then(|class| match class {
                    Ty::Bits(width) => Some(width),
                    _ => None,
                });
            let char_value = arg
                .ty
                .and_then(|ty| classify(self.type_view(), ty).ok())
                .is_some_and(|class| class == Ty::Char);
            let (spec, text) = if let Some(width) = bits_width {
                self.support.need_ints();
                (
                    bits_display_spec(width),
                    format!("({}){}", int_width_of_bits(width).c_type(), value.text),
                )
            } else if char_value {
                self.support.need(Helper::Text);
                (
                    "%s",
                    format!(
                        "faber_char_text_into((uint32_t)({}), (char[5]){{0}})",
                        value.text
                    ),
                )
            } else {
                match value.value {
                    Value::Int => {
                        self.support.need_ints();
                        ("%\" PRId64 \"", value.text)
                    }
                    Value::Exact => {
                        self.support.need(Helper::Text);
                        (
                            "%s",
                            format!("faber_i128_text({}, (char[41]){{0}})", value.text),
                        )
                    }
                    Value::BigInt => {
                        self.support.need(Helper::BigInt);
                        (
                            "%s",
                            format!("faber_magnus_decimal(faber_a, {})", value.text),
                        )
                    }
                    Value::Text => ("%s", value.text),
                    Value::Dynamic => {
                        self.support.need(Helper::Dynamic);
                        (
                            "%s",
                            format!(
                                "faber_valor_show(faber_a, {}, {}, {}, {})",
                                value.text,
                                yes,
                                no,
                                self.text_literal(&tokens.none)?
                            ),
                        )
                    }
                    // The module's locale words: `true` / `false` for an `en`
                    // program, `verum` / `falsum` for a `la` one.
                    Value::Truth => ("%s", format!("({} ? {yes} : {no})", value.text)),
                    Value::List(elem) | Value::Set(elem) => {
                        let display = if elem == Elem::Float32
                            && matches!(&arg.kind, HirExpressionKind::Binary(..))
                        {
                            "faber_list_f32_show_as_float(faber_a, {})".to_owned()
                        } else {
                            self.show_list("{}", elem)?
                        };
                        ("%s", display.replacen("{}", &value.text, 1))
                    }
                    Value::Map(..) => return Err(not_yet("printing a map")),
                    Value::Regex => ("%s", self.show(&value)?),
                    Value::Match => return Err(not_yet("printing a regex match value")),
                    Value::Tensor(_) => (
                        "%s",
                        self.tensor_show(
                            &value,
                            arg.ty,
                            u8::from(crate::tensor::is_fresh_tensor(arg, self.names, self.types)),
                        )?,
                    ),
                    Value::Vector(element, width) => {
                        ("%s", self.vector_show(&value, element, width)?)
                    }
                    Value::Matrix(element, rows, columns) => {
                        ("%s", self.matrix_show(&value, element, rows, columns))
                    }
                    Value::Class(def_id) => ("%s", self.show_genus(&value.text, def_id)?),
                    Value::Record(_) => return Err(not_yet("printing a structural record")),
                    Value::Range => return Err(not_yet("printing a range value")),
                    Value::Opt(inner) => ("%s", self.show_option(&value.text, inner)?),
                    Value::Float => (
                        "%s",
                        format!(
                            "faber_f64_text({}, (char[FABER_F64_TEXT]){{0}})",
                            value.text
                        ),
                    ),
                    Value::Float32 => (
                        "%s",
                        format!(
                            "faber_f32_text({}, (char[FABER_F32_TEXT]){{0}})",
                            value.text
                        ),
                    ),
                    Value::Decimal => {
                        self.support.need(Helper::Decimal);
                        (
                            "%s",
                            format!("faber_dec_text_into({}, (char[48]){{0}})", value.text),
                        )
                    }
                    // A bare `none` prints the locale's none word.
                    Value::None => ("%s", self.text_literal(&tokens.none)?),
                    Value::Func(_) => return Err(not_yet("printing a function value")),
                    Value::Void => return Err(unsupported("printing a call with no result")),
                }
            };
            specs.push(spec);
            values.push(text);
        }
        self.support.need_stdio();
        // `debug` and `warn` write their line to standard error; `print` and
        // `write` to standard output.
        let call = match kind {
            HirOutputKind::Debug | HirOutputKind::Warn => "fprintf(stderr, ",
            HirOutputKind::Print | HirOutputKind::Write => "printf(",
        };
        let mut line = format!("{call}\"{}\\n\"", specs.join(" "));
        for value in values {
            line.push_str(", ");
            line.push_str(&value);
        }
        line.push_str(");");
        if prelude.is_empty() {
            self.line(out, &line);
        } else {
            // Arguments with calls are bound in source order first; the block
            // scopes the temporaries.
            self.line(out, "{");
            self.depth += 1;
            self.line(out, prelude.trim_end());
            self.line(out, &line);
            self.depth -= 1;
            self.line(out, "}");
        }
        Ok(())
    }
}

/// The full-width hexadecimal format fragment for a raw-bits value.
fn bits_display_spec(width: BitsWidth) -> &'static str {
    match width {
        BitsWidth::B8 => "0x%02\" PRIx8 \"",
        BitsWidth::B16 => "0x%04\" PRIx16 \"",
        BitsWidth::B32 => "0x%08\" PRIx32 \"",
        BitsWidth::B64 | BitsWidth::Width(_) => "0x%016\" PRIx64 \"",
    }
}

/// The fill shape of one statement: the exclusive loop's far bound, whether its
/// zero start was implied (`for exclusive n` rather than `for range 0 .. n`), and
/// the loop body. Anything else, including a guard, filter, coordinate binding,
/// written stride, inclusive bound or nonzero start, has no bulk fill.
fn counted_list_fill_shape(statement: &HirStatement) -> Option<(&HirExpression, bool, &HirBlock)> {
    let HirStatementKind::Expr(loop_expr) = &statement.kind else {
        return None;
    };
    let HirExpressionKind::For {
        mode: HirForMode::Range,
        coordinates,
        guard: None,
        filter: None,
        filum: None,
        iter,
        body,
        ..
    } = &loop_expr.kind
    else {
        return None;
    };
    if !coordinates.is_empty() {
        return None;
    }
    let HirExpressionKind::Range {
        start,
        end,
        step: None,
        kind: HirRangeKind::Exclusive,
        implied_start,
        ..
    } = &iter.kind
    else {
        return None;
    };
    if !matches!(start.kind, HirExpressionKind::Literal(HirLiteral::Int(0)))
        || !matches!(
            end.kind,
            HirExpressionKind::Literal(HirLiteral::Int(_)) | HirExpressionKind::Path(_)
        )
    {
        return None;
    }
    Some((end, *implied_start, body))
}

/// Whether `local` is a fresh empty mutable list binding the fill may replace.
///
/// Its initializer must be an empty list value (`[]` or the untyped empty
/// literal), its class must be a list, and it must not be a runtime-provided
/// binding. The caller additionally requires it to be the statement immediately
/// before the loop, so nothing can have aliased it in between.
fn fresh_empty_mutable_list(local: &HirLocal, emitter: &Emitter<'_>) -> bool {
    local.mutable
        && !local.runtime_provided
        && local.init.as_ref().is_some_and(|init| {
            matches!(init.kind, HirExpressionKind::Empty)
                || matches!(&init.kind, HirExpressionKind::Array(elements) if elements.is_empty())
        })
        && fill_element(local, emitter).is_some()
}

/// The list element class and element type of a filled target, or `None` when the
/// binding is not an unbounded list. Aliases and access markers are transparent; a
/// bounded array is excluded because its carrier is fixed and a push at capacity
/// must keep trapping, which the growable fill could not reproduce.
fn fill_element(local: &HirLocal, emitter: &Emitter<'_>) -> Option<(Elem, radix_types::TypeId)> {
    let ty = local.ty?;
    let (_, ty) = emitter.types.peel_access_marker(ty);
    let mut raw = ty;
    while let Type::Alias(_, inner) = emitter.types.get(raw) {
        raw = *inner;
    }
    let element = match emitter.types.get(raw) {
        Type::Array(element) => *element,
        _ => return None,
    };
    let Ty::List(elem) = classify(emitter.type_view(), ty).ok()? else {
        return None;
    };
    Some((elem, element))
}

/// Whether `value` is a literal whose stored bytes are all zero, so a byte fill
/// reproduces it exactly for the scalar element families the fill admits.
fn zero_bit_literal(value: &HirExpression) -> bool {
    match &value.kind {
        HirExpressionKind::Literal(HirLiteral::Int(0))
        | HirExpressionKind::Literal(HirLiteral::Bool(false)) => true,
        HirExpressionKind::Literal(HirLiteral::Float(value))
        | HirExpressionKind::Literal(HirLiteral::FloatText { value, .. }) => {
            *value == 0.0 && value.is_sign_positive()
        }
        _ => false,
    }
}

/// Attach the innermost failing statement's source byte offset to an error.
///
/// A preexisting `offset` argument is preserved unchanged. Otherwise the decimal
/// offset is added as a structured argument and to the fallback message, leaving
/// the issue/target/construct identity intact for diagnostic consumers.
fn located(mut error: CodegenError, offset: u32) -> CodegenError {
    if error.args.iter().any(|arg| arg.name == "offset") {
        return error;
    }
    error.args.push(radix_diagnostics::DiagnosticArg::new(
        "offset",
        offset.to_string(),
    ));
    error.message = format!("{} (byte {offset})", error.message);
    error
}
