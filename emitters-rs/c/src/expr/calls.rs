//! Expression emission helpers for calls.

use super::*;

impl Emitter<'_> {
    /// Emit `call ⊥ default` as one statement expression: the call runs under a fresh
    /// local `faber_chan`, so every fault it emits routes to this expression's handler
    /// instead of the enclosing context, and a set channel evaluates the default into
    /// the bound result. The default is emitted inside the failure branch — lazily
    /// evaluated at run time — and its own failures take the enclosing route unchanged,
    /// matching the analysis contract that `⊥` contains the call, not the fallback.
    /// Works over any single-expression call body: a direct call, a method read such as
    /// `xs.apud(i)`, or a checked window.
    ///
    /// # Errors
    /// Rejects a body with statements or no tail expression, a missing result type, or
    /// a default of another value class; propagates emission failures from the call and
    /// the default.
    pub(super) fn call_default(
        &mut self,
        body: &radix_hir::HirBlock,
        default: &HirExpression,
        expr: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if !body.statements.is_empty() {
            return Err(not_yet("call default body with statements"));
        }
        let Some(call_expr) = body.expr.as_deref() else {
            return Err(unsupported("call default without a call"));
        };
        let Some(ty) = expr.ty else {
            return Err(unsupported("call default without a resolved type"));
        };
        let class = classify(self.type_view(), ty)?;
        self.support.need(Helper::Trap);
        let channel = format!("faber_c{}", self.temps);
        self.temps += 1;
        self.channels.push(channel.clone());
        let value = self.expr(call_expr);
        let popped = self.channels.pop();
        debug_assert_eq!(popped.as_deref(), Some(channel.as_str()));
        let value = value?;
        if value.value == Value::Void {
            // A void call keeps statement shape: success falls through the same
            // `if` the failure path reaches by its handler label.
            let default_value = self.expr(default)?;
            let default_value = self.settle(default_value, class)?;
            if default_value.value != Value::from(class) {
                return Err(unsupported("call default of another value class"));
            }
            let handler = if self.channel_handlers.remove(&channel) {
                format!("{channel}_handler:; ")
            } else {
                String::new()
            };
            let text = wrap(
                &format!("faber_chan {channel} = {{false, NULL}}; "),
                &format!(
                    "{}; {handler}if ({channel}.set) {{ {}; }}",
                    value.text, default_value.text
                ),
            );
            return Ok(Operand::new(text, Value::Void).with_effect(true));
        }
        // Bind the call's value first, so the handler label follows one complete
        // declaration statement and the default overwrites only on failure.
        let mut result = Operand::new(value.text, value.value);
        let declaration = self.bind(&mut result)?;
        let default_value = self.expr(default)?;
        let default_value = self.settle(default_value, class)?;
        if default_value.value != Value::from(class) {
            return Err(unsupported("call default of another value class"));
        }
        let handler = if self.channel_handlers.remove(&channel) {
            format!("{channel}_handler:; ")
        } else {
            String::new()
        };
        let text = wrap(
            &format!("faber_chan {channel} = {{false, NULL}}; {declaration}"),
            &format!(
                "{handler}if ({channel}.set) {{ {} = {}; }} {}",
                result.text, default_value.text, result.text
            ),
        );
        Ok(Operand::new(text, value.value).with_effect(true))
    }

    /// Specialize the C backend's direct identity-generic subset at a concrete type argument.
    /// Other generic function shapes fail closed by name; ordinary generic declarations remain
    /// dormant until a call reaches them, like other source functions.
    pub(super) fn generic_call(
        &mut self,
        callee: &HirExpression,
        type_args: &[radix_types::TypeId],
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return Err(not_yet("generic call through a value"));
        };
        let def_id = *def_id;
        if let Some(sizes) = self.creator_sizes.get(&def_id) {
            if sizes.len() != type_args.len() {
                return Err(not_yet("creator size arguments without C values"));
            }
            let values: Result<Vec<_>, _> = type_args
                .iter()
                .map(|ty| {
                    let radix_types::Type::Param(name) = self.types.get(*ty) else {
                        return Err(not_yet("creator size arguments without C values"));
                    };
                    match radix_types::parse_explicit_size(self.names.resolve_symbol(*name)) {
                        Some(radix_types::ExplicitSize::Natural(value))
                            if i64::try_from(value).is_ok() =>
                        {
                            Ok(format!("INT64_C({value})"))
                        }
                        _ => Err(not_yet("creator size arguments without C values")),
                    }
                })
                .collect();
            return self.invoke_with_sizes(def_id, None, args, &values?);
        }
        let Some(function) = self.generic_functions.get(&def_id).cloned() else {
            if self.generics.contains(&def_id) {
                return Err(not_yet("generic function"));
            }
            return Err(not_yet("call to a function outside the program"));
        };
        if !Self::is_identity_generic(&function, self.types) {
            return self.generic_function_instance(&function, def_id, type_args, args);
        }
        if type_args.len() != 1 {
            return Err(not_yet("generic or propagating call"));
        }
        let class = classify(self.type_view(), type_args[0])?;
        if returns(self.type_view(), type_args[0])? != Some(class) {
            return Err(not_yet("generic identity with a void-like type"));
        }
        let takes_arena =
            self.arena && !(function.is_static || self.static_functions.contains(&def_id));
        let key = (def_id, type_args[0]);
        let name = if let Some(name) = self.generic_instance_names.get(&key) {
            name.clone()
        } else {
            let raw = self.names.resolve_symbol(function.name);
            let name = self
                .items_scope
                .claim(&format!("f_{raw}_generic_{}_{}", def_id.0, type_args[0].0));
            let c_type = self.c_type(class)?;
            let parameter = &function.params[0];
            let Some(kind) = self.names.binding_kind(parameter.def_id) else {
                return Err(unsupported(
                    "generic parameter the name catalog does not classify",
                ));
            };
            let parameter_name = radix_codegen_shared::names::prefixed_binding_name(
                kind,
                self.names.resolve_symbol(parameter.name),
            );
            let return_space = if c_type.ends_with('*') { "" } else { " " };
            let mut prototype_params = Vec::new();
            let mut definition_params = Vec::new();
            if takes_arena {
                prototype_params.push("faber_arena *".to_owned());
                definition_params.push("faber_arena *faber_a".to_owned());
            }
            prototype_params.push(c_type.clone());
            definition_params.push(format!("{c_type} {parameter_name}"));
            let params = if prototype_params.is_empty() {
                "void".to_owned()
            } else {
                prototype_params.join(", ")
            };
            let named_params = definition_params.join(", ");
            let prototype = format!("static {c_type}{return_space}{name}({params});\n");
            let arena_mark = if takes_arena {
                "    (void)faber_a;\n"
            } else {
                ""
            };
            let definition = format!(
                "static {c_type}{return_space}{name}({named_params}) {{\n{arena_mark}    return {parameter_name};\n}}\n"
            );
            self.need_class(class);
            self.generic_instance_names.insert(key, name.clone());
            self.generic_instances.push(crate::GenericInstance {
                prototype,
                definition,
            });
            name
        };
        self.emit_call(
            &name,
            &[class],
            &[false],
            &[Omission::Required],
            Some(class),
            None,
            None,
            args,
            None,
            &[],
            takes_arena,
            None,
        )
    }

    /// Specialize a generic function at a concrete call: one C copy per declaration and
    /// concrete type-argument list, its signature and body classified under the substitution.
    /// A plain synchronous declaration whose arguments are fully concrete `Typus` parameters
    /// is admitted; a generator, kernel, async, failable, test, or command shape, a defaulted
    /// or inferred argument, and any signature the substitution cannot classify stay named
    /// refusals. Repeated calls over one argument list reuse the copy.
    pub(super) fn generic_function_instance(
        &mut self,
        function: &radix_hir::HirFunction,
        def_id: DefId,
        type_args: &[radix_types::TypeId],
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if function.is_generator
            || function.is_async
            || function.is_kernel
            || function.test.is_some()
            || function.cli_args.is_some()
            || function.err_ty.is_some()
            || function.type_params.len() != type_args.len()
            || function.type_params.iter().any(|param| {
                param.kind != radix_syntax::GenericParamKind::Type || param.default.is_some()
            })
            || type_args.iter().any(|arg| {
                matches!(
                    self.types.get(*arg),
                    radix_types::Type::Param(_) | radix_types::Type::Infer(_)
                )
            })
        {
            return Err(not_yet("generic or propagating call"));
        }
        let key = (def_id, type_args.to_vec());
        let synthetic = match self.function_instances.get(&key) {
            Some(synthetic) => *synthetic,
            None => {
                if self.next_function_instance <= self.function_instance_floor {
                    return Err(not_yet("generic function instance id space"));
                }
                let synthetic = DefId(self.next_function_instance);
                self.next_function_instance -= 1;
                self.function_instances.insert(key, synthetic);
                self.function_substs.insert(
                    synthetic,
                    function
                        .type_params
                        .iter()
                        .map(|param| param.name)
                        .zip(type_args.iter().copied())
                        .collect(),
                );
                // The copy's signature is classified under its substitution; the body is
                // written after the current one, in `flush_function_instances`.
                let saved = self.subst.take();
                let signature = self.signature(
                    synthetic,
                    def_id,
                    function,
                    None,
                    Some(synthetic),
                    false,
                    true,
                );
                self.subst = saved;
                signature?;
                self.pending_function_instances.push((synthetic, def_id));
                synthetic
            }
        };
        self.invoke(synthetic, None, args)
    }

    /// Route a path callee to a function-pointer local, variant constructor, or direct call.
    /// An optional-chain method reference is a guarded receiver call; computed callees are
    /// refused. Argument stores are handled by the selected route.
    pub(super) fn call(
        &mut self,
        expr: &HirExpression,
        callee: &HirExpression,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if let HirExpressionKind::OptionalChain(subject, kind) = &callee.kind {
            let radix_hir::HirOptionalChainKind::Member(method) = kind else {
                return Err(not_yet("optional call chaining"));
            };
            return self.optional_method_call(expr, subject, *method, args);
        }
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return Err(not_yet("call through a value"));
        };
        // A call through a function-value local is an indirect call.
        if let Some((name, Ty::Func(id))) = self.local_place(*def_id) {
            return self.call_function_value(&name, id, args);
        }
        if self.variant(*def_id).is_some() {
            return self.construct_variant_call(*def_id, args);
        }
        // An analyzed identity argument can supply its concrete type as the witness.
        // Unresolved arguments still take the ordinary refusal path.
        if let Some(function) = self.generic_functions.get(def_id)
            && Self::is_identity_generic(function, self.types)
            && args.len() == 1
            && let Some(ty) = args[0].expr.ty
            && !matches!(
                self.types.get(ty),
                radix_types::Type::Param(_) | radix_types::Type::Infer(_)
            )
        {
            return self.generic_call(callee, &[ty], args);
        }
        self.invoke(*def_id, None, args)
    }

    /// Emit a call through a local function pointer with a signature in this type table.
    /// `name` is a valid C callee expression; `id` must name the classified `Type::Func`.
    /// The arena argument is present only when the emitter's arena mode is enabled.
    /// Given positional arguments are settled to parameter classes; extra, named, spread,
    /// and unsupported access-marker arguments are rejected. Too few arguments are not
    /// diagnosed here: analysis must establish full arity. Defaults, omitted slots, scalar
    /// caller-cell borrowing, and error channels are not synthesized on this route.
    /// Calls are marked effectful even when the signature has no result.
    ///
    /// # Panics
    /// Panics on an out-of-range signature or recursively visited type ID.
    pub(super) fn call_function_value(
        &mut self,
        name: &str,
        id: u32,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let (params, ret_ty) = {
            let radix_types::Type::Func(sig) = self.types.get(radix_types::TypeId(id)) else {
                return Err(unsupported("function value without a signature"));
            };
            (sig.params.clone(), sig.ret)
        };
        if args.len() > params.len() {
            return Err(unsupported("call with omitted or extra arguments"));
        }
        let mut operands = Vec::with_capacity(params.len() + 1);
        for (arg, param) in args.iter().zip(&params) {
            if arg.name.is_some() || arg.spread {
                return Err(not_yet("named or spread argument"));
            }
            let class = classify(self.type_view(), param.ty)?;
            let shared = matches!(class, Ty::List(_) | Ty::Tensor(_) | Ty::Class(_));
            match arg.marker {
                Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut) if !shared => {
                    return Err(not_yet(
                        "access marker on an argument that is not a list or genus",
                    ));
                }
                Some(radix_hir::HirArgMarker::Axis) => {
                    return Err(not_yet(
                        "access marker on an argument that is not a list or genus",
                    ));
                }
                _ => {}
            }
            let mut operand = self.store_source(&arg.expr, class)?;
            if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                operand = self.copy_value(operand, arg.expr.ty)?;
            }
            operand = self.settle(operand, class)?;
            if operand.value != Value::from(class) {
                return Err(unsupported("value stored without a store check"));
            }
            operands.push(operand);
        }
        let prelude = self.sequence(&mut operands)?;
        let arguments: Vec<String> = operands
            .iter()
            .map(|operand| operand.text.clone())
            .collect();
        let call = self.indirect_call(id, name, &arguments)?;
        let ret = returns(self.type_view(), ret_ty)?;
        let value = ret.map_or(Value::Void, Value::from);
        let text = wrap(&prelude, &call);
        // A boolean result carries its own parentheses like every truth operand.
        let text = if value == Value::Truth && prelude.is_empty() {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, value).with_effect(true))
    }

    /// Recognize the single type-parameter identity shape that can be specialized without
    /// rewriting HIR types; every other generic body remains an explicit C-target refusal.
    pub(super) fn is_identity_generic(
        function: &radix_hir::HirFunction,
        types: &radix_types::TypeTable,
    ) -> bool {
        if function.type_params.len() != 1
            || function.type_params[0].kind != radix_syntax::GenericParamKind::Type
            || function.params.len() != 1
            || function.err_ty.is_some()
            || function.cli_args.is_some()
            || function.is_async
            || function.is_generator
            || function.is_kernel
            || function.test.is_some()
        {
            return false;
        }
        let generic = &function.type_params[0];
        let parameter = &function.params[0];
        if parameter.mode != radix_hir::HirParamMode::Owned
        || parameter.optional
        || parameter.default.is_some()
        || !matches!(types.get(parameter.ty), radix_types::Type::Param(name) if *name == generic.name)
        || !function.ret_ty.is_some_and(|ty| {
            matches!(types.get(ty), radix_types::Type::Param(name) if *name == generic.name)
        })
    {
        return false;
    }
        let Some(body) = &function.body else {
            return false;
        };
        if body.expr.is_some() || body.statements.len() != 1 {
            return false;
        }
        matches!(
            &body.statements[0].kind,
            radix_hir::HirStatementKind::Return(Some(value))
                if matches!(
                    &value.kind,
                    HirExpressionKind::Path(returned_def_id) if *returned_def_id == parameter.def_id
                )
        )
    }

    /// An `ad '<route>' [opener]` stream value: the leaf wrapper for its
    /// route. The leaf gate admits the route's leaf on the target before the
    /// emitter runs; this table is the second admission, so a route whose
    /// prefix has no `runtime/c/<prefix>.h` keeps the emitter's refusal. A
    /// builtin route is never a leaf wrapper. `None` supplies no opener argument;
    /// the emitted wrapper call is effectful and has no expression result. This only
    /// constructs source: the wrapper's I/O happens when the generated program runs.
    pub(super) fn ad_route(
        &mut self,
        route: radix_lexer::Symbol,
        opener: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let route = self.names.resolve_symbol(route).to_owned();
        let Some((prefix, _name)) = route.split_once(':') else {
            return Err(not_yet("stream route"));
        };
        let Some(symbol) = leaf_routes::route_symbol(&route) else {
            return Err(not_yet("stream route"));
        };
        if !leaf_routes::declared(prefix) {
            return Err(not_yet("stream route"));
        }
        let Some(header) = leaf_routes::declared_prefix(prefix) else {
            return Err(not_yet("stream route"));
        };
        self.support.need(Helper::LeafHeader(header));
        // The wrapper's first argument is the arena every `faber_route_*`
        // takes, so the leaf header can allocate its reply.
        self.support.need(Helper::Arena);
        let mut slots = vec!["faber_a".to_owned()];
        if let Some(opener) = opener {
            let operand = self.expr(opener)?;
            slots.push(operand.text);
        }
        Ok(Operand::new(format!("{symbol}({})", slots.join(", ")), Value::Void).with_effect(true))
    }

    /// `read line` / `read`: one stdin line without its terminator, or all of
    /// stdin to EOF. EOF is the runner's Nil, so the slot must be nullable;
    /// the helper returns NULL (none) when no input was consumed. `line = true`
    /// selects the line helper; false reads to EOF. A non-optional-text result type
    /// is refused. Emission requests an arena and marks the operand effectful;
    /// stdin access and allocation occur only in the generated program.
    pub(super) fn read_all(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        let Some(ty) = expr.ty else {
            return Err(unsupported("input read without a resolved type"));
        };
        if classify(self.type_view(), ty)? != Ty::Opt(Inner::Text) {
            return Err(not_yet("input read into a slot that is not string ∪ none"));
        }
        self.support.need(Helper::Arena);
        Ok(Operand::new(
            "faber_read_all(faber_a)".to_owned(),
            Value::Opt(Inner::Text),
        )
        .with_effect(true))
    }

    /// Form a scalar borrow's address from a registered local or a genus field.
    /// A borrowing parameter already holds the address and is forwarded unchanged;
    /// another local uses `&`, while a field uses the emitted genus pointer. Unsupported
    /// places, unknown locals, and field lookup failures reject. The result is C source
    /// only: it carries neither a type tag nor an effect flag for evaluating a field base.
    pub(super) fn caller_address(&mut self, expr: &HirExpression) -> Result<String, CodegenError> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                let Some(local) = self.locals.get(def_id) else {
                    return Err(not_yet("ref or mut argument that is not a local"));
                };
                if self.ref_params.contains(def_id) {
                    return Ok(local.name.clone());
                }
                Ok(format!("(&{})", local.name))
            }
            HirExpressionKind::Field(base, name) => {
                let base = self.expr(base)?;
                let field = self.field_of(&base, *name)?;
                Ok(format!("(&({}->{}))", base.text, field.c_name))
            }
            _ => Err(not_yet("ref or mut argument that is not a plain local")),
        }
    }

    /// A call to a function or method the program defines. Arguments are
    /// checked and narrowed to their parameters; the receiver, when there is
    /// one, heads the sequenced operand list and is passed after the optional arena.
    /// Receiver presence is checked against the signature; the caller must supply the
    /// correct receiver carrier. `None` is valid only for functions without a receiver.
    /// Records non-self calls for declaration reachability; errors do not undo that record.
    ///
    /// # Errors
    /// Rejects unknown or generic callees, a receiver-presence mismatch, unsupported
    /// arguments, and any recursive emission or signature conversion failure.
    ///
    /// # Panics
    /// Panics if recorded omission metadata has fewer entries than parameters, or type
    /// and symbol IDs reached during argument emission are outside their arenas.
    pub(crate) fn invoke(
        &mut self,
        def_id: DefId,
        receiver: Option<Operand>,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        self.invoke_with_sizes(def_id, receiver, args, &[])
    }

    pub(super) fn invoke_with_sizes(
        &mut self,
        def_id: DefId,
        receiver: Option<Operand>,
        args: &[radix_hir::HirCallArg],
        sizes: &[String],
    ) -> Result<Operand, CodegenError> {
        if self.creator_sizes.get(&def_id).map_or(0, Vec::len) != sizes.len() {
            return Err(not_yet("creator size arguments without C values"));
        }
        let Some(function) = self.functions.get(&def_id) else {
            if self.generics.contains(&def_id) {
                return Err(not_yet("generic function"));
            }
            return Err(not_yet("call to a function outside the program"));
        };
        let (name, takes_arena) = {
            let (name, takes_arena) = function.direct_call_target();
            (name.to_owned(), takes_arena)
        };
        let (params, pointees, omissions, ret, err, is_async, generator, sret) = (
            function.params.clone(),
            function.pointee.clone(),
            function.omissions.clone(),
            function.ret,
            function.err,
            function.is_async,
            function.generator,
            function.sret.clone(),
        );
        if generator {
            return Err(not_yet("generator call outside for from"));
        }
        if is_async && self.awaiting_async_function != Some(def_id) {
            return Err(not_yet("async call without await-binding"));
        }
        // A call from a function to itself is no use: a function only it
        // calls is as unused as one nothing calls.
        if self.current != Some(def_id) {
            self.called.insert(def_id);
        }
        if receiver.is_some() != function.receiver.is_some() {
            return Err(unsupported("method called without a receiver"));
        }
        let size_axes = self.size_param_axes.get(&def_id).cloned();
        self.emit_call(
            &name,
            &params,
            &pointees,
            &omissions,
            ret,
            err,
            receiver,
            args,
            size_axes.as_deref(),
            sizes,
            takes_arena,
            sret.as_ref(),
        )
    }

    /// A call to a namespace function another unit defines. The fact carries
    /// the C symbol both sides agreed on and the signature in this unit's
    /// type space; anything this subset cannot call across units refuses by
    /// name. Error channels, optional parameters, and genus-typed signatures are refused.
    /// The first use records an external prototype; subsequent uses of the C symbol
    /// reuse it, so package facts must give that symbol a consistent signature.
    pub(super) fn invoke_imported(
        &mut self,
        import: crate::CImportedFunction,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if let Some(reason) = import.unsupported_reason {
            return Err(not_yet(reason));
        }
        if import.err.is_some() {
            return Err(not_yet("imported function with an error channel"));
        }
        let mut params = Vec::with_capacity(import.params.len());
        let pointees = import
            .params
            .iter()
            .map(|param| {
                if param.optional {
                    return Err(not_yet("imported function with an optional parameter"));
                }
                let borrowed = matches!(
                    param.mode,
                    radix_types::SemanticParamMode::Ref | radix_types::SemanticParamMode::MutRef
                );
                let pointee = if borrowed {
                    crate::ty::classify_ref(self.type_view(), param.ty)?
                } else {
                    None
                };
                let class = match pointee {
                    Some(class) => class,
                    None => classify(self.type_view(), param.ty)?,
                };
                if borrowed
                    && pointee.is_none()
                    && !matches!(
                        class,
                        Ty::List(_)
                            | Ty::Tensor(_)
                            | Ty::Text
                            | Ty::Regex
                            | Ty::Match
                            | Ty::Class(_)
                            | Ty::Opt(Inner::Class(_))
                    )
                {
                    return Err(not_yet("borrowed parameter without a scalar class"));
                }
                if crate::ty::mentions_genus(class) {
                    return Err(not_yet("imported function with a genus-typed parameter"));
                }
                self.need_class(class);
                params.push(class);
                Ok(pointee.is_some())
            })
            .collect::<Result<Vec<bool>, CodegenError>>()?;
        let ret = import
            .ret
            .map(|ty| crate::ty::returns(self.type_view(), ty))
            .transpose()?
            .flatten();
        if let Some(class) = ret {
            if crate::ty::mentions_genus(class) {
                return Err(not_yet("imported function with a genus-typed return"));
            }
            self.need_class(class);
        }
        let omissions = vec![Omission::Required; params.len()];
        let takes_arena = self.arena && !import.is_static;
        let sret = if import.is_static {
            self.static_sret_for_return(import.ret, ret)?
        } else {
            None
        };
        let used = crate::UsedImport {
            c_name: import.c_name.clone(),
            params: params
                .iter()
                .copied()
                .zip(pointees.iter().copied())
                .collect(),
            ret,
            takes_arena,
            sret: sret.clone(),
        };
        // The prototype travels with the first use; a second call reuses it.
        let c_name = import.c_name.clone();
        if self.used_import_names.insert(c_name.clone()) {
            self.used_imports.push(used);
        }
        self.emit_call(
            &c_name,
            &params,
            &pointees,
            &omissions,
            ret,
            None,
            None,
            args,
            None,
            &[],
            takes_arena,
            sret.as_ref(),
        )
    }

    /// Emit the initializer call for a direct local generator invocation.
    pub(crate) fn generator_init_call(
        &mut self,
        def_id: DefId,
        args: &[radix_hir::HirCallArg],
        frame: &str,
    ) -> Result<Operand, CodegenError> {
        let function = self
            .functions
            .get(&def_id)
            .ok_or_else(|| unsupported("generator without a collected signature"))?;
        if !function.generator {
            return Err(unsupported("non-generator passed to generator initializer"));
        }
        let name = format!("{}_init", function.name);
        let params = function.params.clone();
        let pointees = function.pointee.clone();
        let omissions = function.omissions.clone();
        let takes_arena = function.takes_arena;
        self.emit_call(
            &name,
            &params,
            &pointees,
            &omissions,
            None,
            None,
            Some(Operand::new(format!("&{frame}"), Value::Void)),
            args,
            None,
            &[],
            takes_arena,
            None,
        )
    }

    /// Emit the shared direct-call ABI for local functions, methods, and imports.
    ///
    /// Arguments are checked against parameter carriers, with the arena first when
    /// `takes_arena` is true and an error channel last when declared. `params` excludes the receiver.
    /// `ret = None` means no normal value; `err = None` means no error channel. The error
    /// payload class is not inspected here: the generated ABI uses `faber_chan`.
    /// `omissions` must have one entry per parameter (indexed directly); a missing
    /// `pointees` entry means by-value. Defaults are emitted in the caller, and the
    /// receiver, when present, precedes explicit arguments in the sequencing list.
    /// All calls are marked effectful, including void calls. Excess or unfillable
    /// arguments reject; recursive argument and channel-binding errors propagate.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call(
        &mut self,
        name: &str,
        params: &[Ty],
        pointees: &[bool],
        omissions: &[Omission],
        ret: Option<Ty>,
        err: Option<Ty>,
        receiver: Option<Operand>,
        args: &[radix_hir::HirCallArg],
        size_axes: Option<&[Vec<(usize, usize)>]>,
        sizes: &[String],
        takes_arena: bool,
        sret: Option<&crate::static_stack::StaticSret>,
    ) -> Result<Operand, CodegenError> {
        if args.len() > params.len() {
            return Err(unsupported("call with omitted or extra arguments"));
        }
        let mut operands = Vec::with_capacity(params.len() + 1);
        let size_offset = usize::from(receiver.is_some());
        operands.extend(receiver);
        for (index, param) in params.iter().enumerate() {
            // What fills this argument slot: a given argument, the
            // parameter's default, or none. The runner fills a default at
            // the call site (`lower_direct_call_args`), so the same
            // evaluation happens here, in the caller.
            let (expr, marker) = match args.get(index) {
                Some(arg) => {
                    if arg.name.is_some() || arg.spread {
                        return Err(not_yet("named or spread argument"));
                    }
                    (Some(&arg.expr), arg.marker)
                }
                None => match &omissions[index] {
                    Omission::Required => {
                        return Err(unsupported("call with omitted or extra arguments"));
                    }
                    Omission::Default(default) => (Some(default.as_ref()), None),
                    Omission::Omitted => (None, None),
                },
            };
            let pointer = pointees.get(index).copied().unwrap_or(false);
            operands.push(self.invoke_argument(*param, pointer, expr, marker)?);
        }
        let (bindings, guard) =
            self.size_guard(size_axes, params, pointees, &mut operands, size_offset)?;
        let prelude = format!("{bindings}{}", self.sequence(&mut operands)?);
        let prelude = format!("{prelude}{guard}");
        let channel = err.map(|_| {
            let name = format!("faber_t{}", self.temps);
            self.temps += 1;
            name
        });
        let mut slots = Vec::with_capacity(operands.len() + 2);
        if takes_arena {
            slots.push("faber_a".to_owned());
        } else if let Some(sret) = sret {
            slots.push(self.alloc_static_sret_arg(sret)?);
        }
        slots.extend(sizes.iter().cloned());
        slots.extend(operands.iter().map(|operand| operand.text.clone()));
        if let Some(channel) = &channel {
            slots.push(format!("&{channel}"));
        }
        let list = slots.join(", ");
        let value = ret.map_or(Value::Void, Value::from);
        let mut call = format!("{name}({list})");
        // A sized result is a C `intN_t`; it widens to the value form the
        // arithmetic and `print` take.
        match ret {
            Some(
                Ty::Sized(IntWidth::U64)
                | Ty::Modular(IntWidth::U64)
                | Ty::Saturating(IntWidth::U64),
            ) => call = format!("((faber_i128){call})"),
            Some(Ty::Sized(_) | Ty::Modular(_) | Ty::Saturating(_)) => {
                call = format!("((int64_t){call})");
            }
            _ => {}
        }
        // An unhandled text-payload fault traps with the payload itself, the
        // runner's unhandled form; other payload classes keep the generic trap.
        let unhandled = match err {
            Some(Ty::Text) => {
                let channel_name = channel.as_deref().unwrap_or_default();
                self.support.need(Helper::Trap);
                Some(format!(
                    "faber_trap_dynamic((const char *)({channel_name}).value);"
                ))
            }
            _ => None,
        };
        let has_channel = channel.is_some();
        let text = self.invoke_channel(
            &prelude,
            call,
            value,
            channel.as_deref(),
            unhandled.as_deref(),
        )?;
        // A boolean result carries its own parentheses like every truth operand.
        let text = if value == Value::Truth && prelude.is_empty() && !has_channel {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, value).with_effect(true))
    }

    /// Emit the run-time extent comparison a size-generic call makes before it runs.
    ///
    /// Each size parameter's `(argument, axis)` places come from the callee declaration;
    /// every place is bound to a temporary first, so an argument expression is evaluated
    /// once. Extents then read the argument tensor's carrier shape, through the pointer
    /// when the parameter takes the caller's handle (`pointees`). A disagreeing call
    /// traps with the runner's shape-mismatch words. The returned binding text precedes
    /// ordinary call sequencing, and the guard text follows it.
    pub(super) fn size_guard(
        &mut self,
        size_axes: Option<&[Vec<(usize, usize)>]>,
        params: &[Ty],
        pointees: &[bool],
        operands: &mut [Operand],
        offset: usize,
    ) -> Result<(String, String), CodegenError> {
        let Some(groups) = size_axes else {
            return Ok((String::new(), String::new()));
        };
        let mut indices: Vec<usize> = groups
            .iter()
            .flat_map(|group| group.iter().map(|(index, _)| *index))
            .collect();
        indices.sort_unstable();
        indices.dedup();
        let mut bindings = String::new();
        for index in indices {
            let Some(operand) = operands.get_mut(offset + index) else {
                return Err(unsupported("size parameter bound by an omitted argument"));
            };
            if operand.constant.is_none() && operand.value != Value::Void {
                bindings.push_str(&self.bind(operand)?);
            }
        }
        // An installed handler or the enclosing function's error channel receives
        // the mismatch, so its text must outlive this statement: the arena owns a
        // copy of the formatted reason. Without a destination the run traps with
        // the same words from the stack buffer.
        let catchable = self.channels.last().is_some()
            || self
                .current
                .and_then(|current| self.functions.get(&current))
                .is_some_and(|current| current.err.is_some());
        if catchable {
            self.support.need(Helper::Arena);
        }
        let mut guard = String::new();
        for group in groups {
            if group.len() < 2 {
                continue;
            }
            let mut extents = Vec::with_capacity(group.len());
            for (index, axis) in group {
                let Some(operand) = operands.get(offset + *index) else {
                    return Err(unsupported("size parameter bound by an omitted argument"));
                };
                let Some(Ty::Tensor(elem)) = params.get(*index) else {
                    return Err(not_yet("size parameter bound by a non-tensor argument"));
                };
                self.support.need(Helper::Tensor(elem.family()));
                let place = if pointees.get(*index).copied().unwrap_or(false) {
                    format!("(*{})", operand.text)
                } else {
                    operand.text.clone()
                };
                extents.push(format!(
                    "faber_tensor_{}_shape({})[{}]",
                    elem.marker(),
                    place,
                    axis
                ));
            }
            let cell = format!("faber_g{}", self.temps);
            self.temps += 1;
            guard.push_str(&format!("int64_t {cell} = {}; ", extents[0]));
            for other in &extents[1..] {
                if catchable && self.current_is_static_body() {
                    self.support.need(Helper::Text);
                    let route = self.fault_route("faber_reason.s");
                    guard.push_str(&format!(
                        "if ({cell} != {other}) {{ \
                         static _Thread_local struct {{ int64_t bytes; int64_t cps; char s[128]; }} faber_reason; \
                         int faber_rn = snprintf(faber_reason.s, sizeof faber_reason.s, \
                         \"tensor runtime shape mismatch: %\" PRId64 \" != %\" PRId64, {cell}, {other}); \
                         size_t faber_rl = faber_rn > 0 ? ((size_t)faber_rn < sizeof faber_reason.s ? (size_t)faber_rn : sizeof faber_reason.s - 1) : 0; \
                         faber_reason.bytes = (int64_t)faber_rl; \
                         faber_reason.cps = (int64_t)faber_rl; \
                         {route} }} "
                    ));
                } else {
                    let reason = format!(
                        "char faber_reason[128]; (void)snprintf(faber_reason, \
                         sizeof faber_reason, \"tensor runtime shape mismatch: %\" \
                         PRId64 \" != %\" PRId64, {cell}, {other}); "
                    );
                    let route = if catchable {
                        self.support.need(Helper::Arena);
                        self.fault_route(
                            "faber_text_copy(faber_a, faber_reason, strlen(faber_reason))",
                        )
                    } else {
                        self.support.need(Helper::Trap);
                        "faber_trap(faber_reason);".to_owned()
                    };
                    guard.push_str(&format!("if ({cell} != {other}) {{ {reason}{route} }} "));
                }
            }
        }
        Ok((bindings, guard))
    }

    /// Lower one argument to a parameter's carrier or address representation.
    /// `expr = None` is an omitted optional slot, filled with none; `pointer` selects
    /// scalar borrowing. A borrowed value without a caller cell uses a compound literal
    /// whose lifetime covers the call. Unsupported places and class mismatches reject.
    /// By-value sized integers get an `argument` store label; optional values settle to
    /// their payload representation before wrapping. Other by-value carriers must already
    /// match, rather than relying on implicit C conversions.
    ///
    /// Address operands use `Value::Void` and start without an effect flag; `sequence`
    /// leaves them inline. This path therefore supplies no ordering guarantee for effects
    /// in an address or compound-literal initializer.
    pub(super) fn invoke_argument(
        &mut self,
        param: Ty,
        pointer: bool,
        expr: Option<&HirExpression>,
        marker: Option<radix_hir::HirArgMarker>,
    ) -> Result<Operand, CodegenError> {
        let shared = matches!(param, Ty::List(_) | Ty::Tensor(_) | Ty::Class(_));
        match marker {
            // Lists and genera already alias through their pointer representation; scalars
            // require a pointer parameter to expose the caller's cell. `copy_value` only
            // duplicates its supported list/genus forms; `own` adds no copy.
            Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut)
                if !shared && !pointer =>
            {
                return Err(not_yet(
                    "access marker on an argument that is not a list or genus",
                ));
            }
            Some(radix_hir::HirArgMarker::Axis) => {
                return Err(not_yet(
                    "access marker on an argument that is not a list or genus",
                ));
            }
            _ => {}
        }
        let Some(expr) = expr else {
            if pointer {
                // An omitted `optional` slot: the callee reads a none cell.
                // A compound literal's address lives for the call.
                let none = self.none_of(param)?;
                return Ok(Operand::new(format!("(&{})", none.text), Value::Void));
            }
            return self.none_of(param);
        };
        // A `ref`/`mut` scalar parameter takes the address of the caller's
        // cell (or the pointer a borrowing parameter already holds).
        if pointer {
            if matches!(
                marker,
                Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut)
            ) {
                return Ok(Operand::new(self.caller_address(expr)?, Value::Void));
            }
            // A `ref` parameter called with a value has no caller cell:
            // the runner has nothing to write back, so a compound literal
            // at block scope — which lives for the whole block — is the
            // exact view.
            let class = param;
            let value = self.store_source(expr, param)?;
            let operand = self.settle(value, class)?;
            if operand.value != Value::from(class) {
                return Err(unsupported("value stored without a store check"));
            }
            let c_type = self.c_type(class)?;
            let address = match class {
                Ty::Opt(_) => format!("(&{})", operand.text),
                _ => format!("(&(({c_type}){{ {} }}))", operand.text),
            };
            return Ok(Operand::new(address, Value::Void));
        }
        let mut operand = self.store_source(expr, param)?;
        // Supported mutable aggregates must be duplicated before the callee can alias them.
        if marker == Some(radix_hir::HirArgMarker::Copy) {
            operand = self.copy_value(operand, expr.ty)?;
        }
        // An argument carries no store node in HIR, but the runner checks
        // it as a store and names it `argument`; the C target does the same.
        if let Ty::Sized(width) = param {
            if matches!(operand.value, Value::Int | Value::Exact) && operand.stored != Some(param) {
                operand = self.store_sized(&operand, width, "\"argument\"");
            }
        } else if matches!(param, Ty::Modular(_) | Ty::Saturating(_))
            && matches!(operand.value, Value::Int | Value::Exact)
            && operand.stored != Some(param)
        {
            // Policy words apply their reduction/clamp at the parameter store too.
            // A call argument has no dedicated HIR store node, so normalize it here.
            operand = self.settle(operand, param)?;
        } else if operand.value == Value::Exact && param == Ty::Int {
            if operand.constant.is_some() {
                // ruling: integers are capped at 64 bits (ruling 17)
                return Err(impossible("integer constant beyond i64"));
            }
            operand.text = self.store_exact(&operand, "\"argument\"");
            operand.value = Value::Int;
            operand.narrow = None;
        }
        // A present value passed to an optional parameter is wrapped, and a static
        // function value widens cleanly into a non-static parameter with the same C ABI.
        if matches!(param, Ty::Opt(_) | Ty::Func(_) | Ty::Record(_)) {
            operand = self.settle(operand, param)?;
        }
        if operand.value != Value::from(param) {
            return Err(unsupported("value stored without a store check"));
        }
        Ok(operand)
    }

    /// The failure route for one raised channel fault whose payload is text: the
    /// active handler's channel and its label, else the caller's `faber_e` and
    /// `faber_fail`, else a program-logic abort with the payload. Callers place the
    /// returned statements behind their own guard and never assume the route returns.
    /// A handled route names the handler label, so registration in
    /// `channel_handlers` is what makes the enclosing block emit that label.
    pub(crate) fn fault_route(&mut self, payload: &str) -> String {
        self.fault_route_kind(
            payload,
            radix_runtime_contract::trap::TrapKind::ProgramLogic,
        )
    }

    /// [`Self::fault_route`] with the uncaught failure kind chosen by the caller.
    ///
    /// Handled and propagating routes carry only the payload, so the kind matters
    /// only when neither exists. A conversion failure reaches the same handler as
    /// any other channel fault but ends an uncaught run with the runner's
    /// conversion class instead of the program-logic default.
    pub(crate) fn fault_route_kind(
        &mut self,
        payload: &str,
        kind: radix_runtime_contract::trap::TrapKind,
    ) -> String {
        if let Some(active_channel) = self.channels.last().cloned() {
            self.channel_handlers.insert(active_channel.clone());
            return format!(
                "{active_channel} = (faber_chan){{true, (const void *)({payload})}}; goto {active_channel}_handler;"
            );
        }
        let caller_has_channel = self
            .current
            .and_then(|current| self.functions.get(&current))
            .is_some_and(|current| current.err.is_some());
        if caller_has_channel {
            return format!(
                "*faber_e = (faber_chan){{true, (const void *)({payload})}}; goto faber_fail;"
            );
        }
        self.support.need(Helper::Trap);
        if kind == radix_runtime_contract::trap::TrapKind::ProgramLogic {
            format!("faber_trap_dynamic({payload});")
        } else {
            format!("{};", crate::trap::c_trap(payload, kind))
        }
    }

    /// Wrap a call with its optional `faber_chan` and preserve the normal result.
    /// `channel = None` only wraps the sequencing prelude. Otherwise a set error first
    /// jumps to the active handler, or propagates to the caller's channel, or traps when
    /// neither exists. A value-returning call is bound before testing the channel so
    /// it runs once; handler labels and trap support are recorded as needed.
    pub(super) fn invoke_channel(
        &mut self,
        prelude: &str,
        call: String,
        value: Value,
        channel: Option<&str>,
        unhandled: Option<&str>,
    ) -> Result<String, CodegenError> {
        if let Some(channel) = channel {
            let failure = if self.lane_store_log.is_some() {
                format!(
                    "if ({channel}.set) {{ *fault_lane = linear; *fault_error = (void *)({channel}).value; return 1; }}"
                )
            } else {
                let caller_has_channel = self
                    .current
                    .and_then(|current| self.functions.get(&current))
                    .is_some_and(|current| current.err.is_some());
                if let Some(active_channel) = self.channels.last().cloned() {
                    self.channel_handlers.insert(active_channel.clone());
                    format!(
                        "if ({channel}.set) {{ {active_channel} = {channel}; goto {active_channel}_handler; }}"
                    )
                } else if caller_has_channel {
                    format!("if ({channel}.set) {{ *faber_e = {channel}; goto faber_fail; }}")
                } else if let Some(with_payload) = unhandled {
                    format!("if ({channel}.set) {with_payload}")
                } else {
                    self.support.need(Helper::Trap);
                    format!(
                        "if ({channel}.set) {{ {} }}",
                        crate::trap::c_trap_lit(
                            "unhandled error",
                            radix_runtime_contract::trap::TrapKind::ProgramLogic,
                        )
                    )
                }
            };
            let channel_init = format!("faber_chan {channel} = {{false, NULL}}; ");
            if value == Value::Void {
                Ok(wrap(
                    &format!("{channel_init}{prelude}"),
                    &format!("{call}; {failure}"),
                ))
            } else {
                let mut result = Operand::new(call, value);
                let declaration = self.bind(&mut result)?;
                Ok(wrap(
                    &format!("{channel_init}{prelude}{declaration}"),
                    &format!("{failure} {}", result.text),
                ))
            }
        } else {
            Ok(wrap(prelude, &call))
        }
    }
}
