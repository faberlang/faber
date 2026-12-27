//! Expression emission helpers for stores.

use super::*;

impl Emitter<'_> {
    /// Consume an analyzed implicit-store node using its destination type and site label.
    /// Store metadata supplies range-failure context; explicit calls and other consumers
    /// without such a node also normalize through `settle` or argument-store handling.
    pub(super) fn implicit_store(
        &mut self,
        source: &HirExpression,
        slot: radix_types::TypeId,
        site: &HirStoreSite,
    ) -> Result<Operand, CodegenError> {
        let class = classify(self.type_view(), slot)?;
        // A ranged cell applies its range to the exact source value before the
        // width policy, so its source takes no modular (early-reducing) mode.
        let value = if self.keeps_exact_source(slot) {
            self.checked_expr(source)?
        } else {
            self.store_source(source, class)?
        };
        let parts = self.type_view().ranged_int_parts(slot);
        let value = self.ranged_store(value, parts, site)?;
        self.store(value, class, site)
    }

    /// Apply a store's destination representation and checks, preserving source effects.
    ///
    /// Returns an expression yielding the stored read carrier; this does not assign a C
    /// cell. The enclosing declaration, assignment, or call owns that write. `site` supplies
    /// the user-facing runtime failure label. Sized integers use range helpers or a known
    /// in-range constant; exact-to-`int` uses `store_exact`. Words
    /// reduce or clamp, bits cast after rejecting known out-of-range constants, decimals
    /// round to scale eight, and present optionals wrap their payload. Float widths use
    /// C casts. Some already-matching carriers pass through without adding store metadata.
    ///
    /// # Errors
    /// Rejects incompatible classes, out-of-range bits constants, or text labels that
    /// cannot be emitted. Dynamic integer and decimal range failures trap at runtime.
    ///
    /// # Panics
    /// Panics if a named store label contains a symbol outside the name catalog's interner.
    pub(crate) fn store(
        &mut self,
        value: Operand,
        class: Ty,
        site: &HirStoreSite,
    ) -> Result<Operand, CodegenError> {
        match (class, value.value) {
            (Ty::Regex, Value::Regex)
            | (Ty::Match, Value::Match)
            | (Ty::Int | Ty::Char, Value::Int)
            | (Ty::Text, Value::Text)
            | (Ty::Bool, Value::Truth)
            | (Ty::Float, Value::Float)
            | (Ty::Float32, Value::Float32)
            | (Ty::BigInt, Value::BigInt) => Ok(value),
            (Ty::BigInt, Value::Int | Value::Exact) => {
                let effect = value.effect;
                let text = self.magnus_value(&value);
                Ok(Operand::new(text, Value::BigInt).with_effect(effect))
            }
            // A store across the two float widths is the C cast: `f32`
            // narrows, `float` widens.
            (Ty::Float32, Value::Float) => Ok(Operand::new(
                format!("((float){})", value.text),
                Value::Float32,
            )
            .with_effect(value.effect)),
            (Ty::Float, Value::Float32) => Ok(Operand::new(
                format!("((double){})", value.text),
                Value::Float,
            )
            .with_effect(value.effect)),
            (Ty::Tensor(slot), Value::Tensor(elem)) if slot == elem => Ok(value),
            (Ty::Vector(slot, width), Value::Vector(elem, source_width))
                if slot == elem && width == source_width =>
            {
                Ok(value)
            }
            (Ty::Matrix(slot, rows, columns), Value::Matrix(elem, source_rows, source_columns))
                if slot == elem && rows == source_rows && columns == source_columns =>
            {
                Ok(value)
            }
            (Ty::List(slot), Value::List(elem)) if slot == elem => Ok(value),
            (Ty::Class(slot), Value::Class(genus)) if slot == genus => Ok(value),
            (Ty::Int, Value::Exact) => {
                let at = self.text_literal(&self.store_position(site))?;
                let text = self.store_exact(&value, &at);
                Ok(Operand::new(text, Value::Int).with_effect(value.effect))
            }
            (Ty::Int, Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let at = self.text_literal(&self.store_position(site))?;
                let low = i128::from(i64::MIN);
                let high = i128::from(i64::MAX);
                Ok(Operand::new(
                    format!(
                        "((int64_t)faber_magnus_store(faber_a, {}, {}, {}, \"i64\", {at}))",
                        value.text,
                        crate::conversio::bound_text(low),
                        crate::conversio::bound_text(high),
                    ),
                    Value::Int,
                )
                .with_effect(value.effect))
            }
            (Ty::Sized(width), Value::Int | Value::Exact) => {
                let at = self.text_literal(&self.store_position(site))?;
                Ok(self.store_sized(&value, width, &at))
            }
            (Ty::Sized(width), Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let at = self.text_literal(&self.store_position(site))?;
                let (low, high) = width.range();
                let c_type = width.c_type();
                Ok(Operand::new(
                    format!(
                        "(({c_type})faber_magnus_store(faber_a, {}, {}, {}, \"{}\", {at}))",
                        value.text,
                        crate::conversio::bound_text(low),
                        crate::conversio::bound_text(high),
                        width.marker(),
                    ),
                    Value::from(Ty::Sized(width)),
                )
                .with_effect(value.effect))
            }
            (Ty::Bits(width), Value::Int | Value::Exact) => Self::store_bits(&value, width),
            // A modular word reduces modulo 2^W at the store; a saturating
            // word clamps. Both are total (they never trap).
            (Ty::Modular(width), Value::Int | Value::Exact) => {
                Ok(self.store_word(&value, Ty::Modular(width), "wrapping", width))
            }
            (Ty::Modular(width), Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let reduced = Operand::new(
                    format!("faber_magnus_mod({}, {})", value.text, width.bits()),
                    Value::Exact,
                )
                .with_effect(value.effect);
                Ok(self.store_word(&reduced, Ty::Modular(width), "wrapping", width))
            }
            (Ty::Saturating(width), Value::Int | Value::Exact) => {
                Ok(self.store_word(&value, Ty::Saturating(width), "saturating", width))
            }
            (Ty::Saturating(width), Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let (low, high) = width.range();
                let clamped = Operand::new(
                    format!(
                        "faber_magnus_clamp({}, {}, {})",
                        value.text,
                        crate::conversio::bound_text(low),
                        crate::conversio::bound_text(high)
                    ),
                    Value::Exact,
                )
                .with_effect(value.effect);
                Ok(self.store_word(&clamped, Ty::Saturating(width), "saturating", width))
            }
            (Ty::Opt(slot), Value::Opt(inner)) if slot == inner => Ok(value),
            (Ty::Opt(Inner::Sized(dst)), Value::Opt(Inner::Saturating(src))) if dst == src => {
                let mut value = value;
                value.value = Value::Opt(Inner::Sized(dst));
                value.stored = Some(Ty::Opt(Inner::Sized(dst)));
                Ok(value)
            }
            (
                Ty::Opt(inner @ (Inner::Sized(_) | Inner::Saturating(_))),
                Value::Int | Value::Exact,
            ) => {
                let narrowed = self.store(value, inner.ty(), site)?;
                Ok(self.some_value(&narrowed, inner))
            }
            (Ty::Opt(inner), form) if form == Value::from(inner.ty()) => {
                Ok(self.some_value(&value, inner))
            }
            // An exact value stored into `int ∪ none` narrows to `int` first.
            (Ty::Opt(inner), Value::Exact) if inner == Inner::Int => {
                let narrowed = self.store(value, Ty::Int, site)?;
                Ok(self.some_value(&narrowed, inner))
            }
            // A decimal rounds half-even to scale 8 at the store and checks
            // the `i64` carrier. Nothing else in this subset stores one.
            (Ty::Decimal, Value::Decimal) => {
                let at = self.text_literal(&self.store_position(site))?;
                self.support.need(Helper::Decimal);
                let text = format!("faber_dec_of(faber_dec_store({}, {at}, \"\"))", value.text);
                let mut operand = Operand::new(text, Value::Decimal).with_effect(value.effect);
                operand.stored = Some(Ty::Decimal);
                Ok(operand)
            }
            _ => Err(not_yet("conversion between value classes")),
        }
    }

    /// Emit a flat tensor arg-extremum scan for the scalar C route. NaNs lose to
    /// every number, all-NaN input keeps index zero, and strict comparisons preserve
    /// the first index on ties. The optional result carrier handles a possibly empty
    /// source; rank-one nonempty source types use a plain integer result.
    pub(crate) fn tensor_arg_extremum_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if let Some(error) =
            crate::error::reduction_binder_conversion_refusal_if_carried(expression)
        {
            return Err(error);
        }
        let HirExpressionKind::Reduction {
            op,
            source,
            coordinates,
            walk_coordinates,
            lockstep,
            group,
            filum,
            binding,
            body,
            identity,
            mutable,
            ..
        } = &expression.kind
        else {
            return Err(not_yet("tensor arg-extremum outside its reduction"));
        };
        if !matches!(
            op,
            radix_hir::HirReductionOp::ArgMax | radix_hir::HirReductionOp::ArgMin
        ) || !lockstep.is_empty()
            || coordinates.len() > 1
            || walk_coordinates.len() > 1
            || (!coordinates.is_empty() && !walk_coordinates.is_empty())
            || group.is_some()
            || filum.is_some()
            || *mutable
            || identity.is_some()
        {
            return Err(not_yet("tensor arg-extremum outside the flat C subset"));
        }
        if (body.is_some() || !coordinates.is_empty() || !walk_coordinates.is_empty())
            && source
                .ty
                .and_then(|ty| crate::tensor::tensor_shape_rank(self.types, ty))
                != Some(1)
        {
            return Err(not_yet("tensor arg-extremum outside the flat C subset"));
        }
        let term = match (binding, body) {
            (None, None) => None,
            (Some(_), Some(body)) if body.statements.is_empty() => body.expr.as_deref(),
            (Some(_), Some(body)) if body.expr.is_none() && body.statements.len() == 1 => {
                match &body.statements[0].kind {
                    radix_hir::HirStatementKind::Return(Some(term)) => Some(term),
                    _ => return Err(not_yet("tensor arg-extremum outside the flat C subset")),
                }
            }
            _ => return Err(not_yet("tensor arg-extremum outside the flat C subset")),
        };
        if body.is_some() && term.is_none() {
            return Err(not_yet("tensor arg-extremum outside the flat C subset"));
        }
        let mut tensor = self.expr(source)?;
        let Value::Tensor(elem @ (TensorElem::Float | TensorElem::Float32)) = tensor.value else {
            return Err(not_yet("tensor arg-extremum outside f32/f64"));
        };
        let result = expression
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?
            .ok_or_else(|| unsupported("tensor arg-extremum without a result type"))?;
        let optional = match result {
            Ty::Int => false,
            Ty::Opt(Inner::Int) => true,
            _ => {
                return Err(not_yet("tensor arg-extremum result outside integer index"));
            }
        };

        self.support.need(Helper::Tensor(elem.family()));
        self.support.need_ints();
        self.need_class(Ty::Tensor(elem));
        if optional {
            self.need_class(Ty::Opt(Inner::Int));
        }
        let prelude = self.bind(&mut tensor)?;
        let n = self.temps;
        self.temps += 1;
        let found = format!("faber_found{n}");
        let winner = format!("faber_winner{n}");
        let index = format!("faber_index{n}");
        let candidate = format!("faber_candidate{n}");
        let best = format!("faber_best{n}");
        let operator = if *op == radix_hir::HirReductionOp::ArgMax {
            ">"
        } else {
            "<"
        };
        let mut declarations = String::new();
        if let Some((id, _)) = binding {
            let name = format!("faber_arg{n}");
            declarations.push_str(&format!(
                "{} {name} = faber_tensor_{}_flat_at({}, {index}); (void){name}; ",
                elem.c_type(),
                elem.marker(),
                tensor.text
            ));
            self.locals.insert(
                *id,
                crate::Local {
                    name,
                    ty: elem.ty(),
                    constant: None,
                },
            );
        }
        for (id, _) in coordinates.iter().chain(walk_coordinates.iter()) {
            let name = format!("faber_coord{n}");
            declarations.push_str(&format!(
                "int64_t {name} = (int64_t){index}; (void){name}; "
            ));
            self.locals.insert(
                *id,
                crate::Local {
                    name,
                    ty: Ty::Int,
                    constant: None,
                },
            );
        }
        let candidate_value = if let Some(term) = term {
            let value = self.expr(term)?;
            if !matches!(value.value, Value::Float | Value::Float32) {
                return Err(not_yet("tensor arg-extremum with non-floating term"));
            }
            value.text
        } else {
            format!(
                "faber_tensor_{}_flat_at({}, {index})",
                elem.marker(),
                tensor.text
            )
        };
        let text = format!(
            "(__extension__ ({{ bool {found} = false; int64_t {winner} = 0; double {best} = 0; for (int64_t {index} = 0; {index} < faber_tensor_{marker}_length({tensor}); ++{index}) {{ {declarations} double {candidate} = {candidate_value}; if (!{found} || (isnan({best}) ? !isnan({candidate}) : (!isnan({candidate}) && {candidate} {operator} {best}))) {{ {found} = true; {winner} = (int64_t){index}; {best} = {candidate}; }} }} {result}; }}))",
            marker = elem.marker(),
            tensor = tensor.text,
            result = if optional {
                format!("((faber_opt_i64){{{found}, {winner}}})")
            } else {
                winner.clone()
            }
        );
        let text = crate::expr::wrap(&prelude, &text);
        let value = if optional {
            Value::Opt(Inner::Int)
        } else {
            Value::Int
        };
        Ok(Operand::new(text, value).with_effect(true))
    }

    /// Emit a whole-tensor `max`/`min` reduction over a float-family tensor source.
    ///
    /// The fold runs in binary64 with the runner's NaN-skipping extrema. The
    /// result follows the checker's class: a plain scalar when the source is
    /// statically non-empty, and an optional carrier whose none is the runner's
    /// nil for an empty source otherwise, so a following `coalesce` reads it
    /// through the ordinary optional paths. Binderless `apud` coordinates are
    /// inert and accepted. Integer elements keep a named refusal: the fold's
    /// binary64 scalar cannot be reinterpreted as element bits, matching the
    /// other whole-tensor extrema lowerings.
    ///
    /// # Errors
    /// Rejects by name: non-float element families, result classes outside the
    /// float scalars and their optionals, and receiver class mismatches.
    pub(crate) fn tensor_extremum_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if let Some(error) =
            crate::error::reduction_binder_conversion_refusal_if_carried(expression)
        {
            return Err(error);
        }
        let HirExpressionKind::Reduction {
            op, source, filter, ..
        } = &expression.kind
        else {
            return Err(not_yet("tensor extremum outside its reduction"));
        };
        if filter.is_some() {
            return Err(not_yet("filtered tensor extremum reduction"));
        }
        let direction = if *op == radix_hir::HirReductionOp::Max {
            "max"
        } else {
            "min"
        };
        let elem = match source
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?
        {
            Some(Ty::Tensor(elem @ (TensorElem::Float | TensorElem::Float32))) => elem,
            _ => {
                return Err(not_yet(
                    "whole-tensor extrema outside the float element families",
                ));
            }
        };
        let result = expression
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?
            .ok_or_else(|| unsupported("tensor extremum without a result type"))?;
        let inner = match result {
            Ty::Opt(inner @ (Inner::Float | Inner::Float32)) => Some(inner),
            Ty::Float | Ty::Float32 => None,
            _ => {
                return Err(not_yet(
                    "tensor extremum result outside the float scalar classes",
                ));
            }
        };
        self.support.need(Helper::Tensor(elem.family()));
        self.support
            .need(Helper::TensorExtremum(elem.family(), direction));
        self.need_class(Ty::Tensor(elem));
        if let Some(inner) = inner {
            self.need_class(Ty::Opt(inner));
        }
        let tensor = self.expr(source)?;
        if tensor.value != Value::Tensor(elem) {
            return Err(unsupported("tensor receiver element family mismatch"));
        }
        let release = u8::from(crate::tensor::is_fresh_tensor(
            source, self.names, self.types,
        ));
        let call = format!(
            "faber_tensor_{}_{direction}_opt({}, {release}u)",
            elem.marker(),
            tensor.text
        );
        let (text, class) = match result {
            Ty::Opt(Inner::Float) => (call, Value::Opt(Inner::Float)),
            Ty::Opt(Inner::Float32) => {
                // A binary32 payload shares the binary64 optional slot; the
                // fold of binary32 cells is exactly a binary32 value, so the
                // cast keeps the carrier honest without changing the fold.
                let slot = format!("faber_o{}", self.temps);
                self.temps += 1;
                (
                    format!(
                        "(__extension__ ({{ faber_opt_f64 {slot} = {call}; \
                         (faber_opt_f64){{{slot}.has, (double)(float){slot}.value}}; }}))"
                    ),
                    Value::Opt(Inner::Float32),
                )
            }
            // A plain scalar result means the source is statically non-empty,
            // so the non-empty scalar contract's trap cannot fire.
            Ty::Float32 => (
                format!(
                    "(float)faber_tensor_{}_{direction}({}, {release}u)",
                    elem.marker(),
                    tensor.text
                ),
                Value::Float32,
            ),
            _ => (
                format!(
                    "faber_tensor_{}_{direction}({}, {release}u)",
                    elem.marker(),
                    tensor.text
                ),
                Value::Float,
            ),
        };
        Ok(Operand::new(text, class).with_effect(tensor.effect))
    }

    /// Check an integer store at `width` and return that cell's widened read carrier.
    /// `value` must be an integer; `at` is a C string expression for the store label.
    /// An in-range constant needs no helper, while all other values (even known bad
    /// constants) use `faber_store_<w>` and may trap at runtime. Sets `stored` so a
    /// subsequent settling step can reuse the check; only the constant path keeps folds.
    pub(crate) fn store_sized(&mut self, value: &Operand, width: IntWidth, at: &str) -> Operand {
        let class = Ty::Sized(width);
        let (low, high) = width.range();
        let mut operand = if value.constant.is_some_and(|c| (low..=high).contains(&c)) {
            let mut operand = Self::cell_read(&value.text, class);
            // A constant keeps its own literal text; only the cell's value
            // form matters here.
            operand.text.clone_from(&value.text);
            operand.value = Value::from(class);
            operand.constant = value.constant;
            operand.narrow.clone_from(&value.narrow);
            operand
        } else {
            self.support.need(Helper::SizedStore);
            let call = format!("faber_store_{}({}, {at})", width.marker(), value.text);
            if width == IntWidth::U64 {
                Operand::new(format!("((faber_i128){call})"), Value::Exact)
            } else {
                Operand::new(format!("((int64_t){call})"), Value::Int)
            }
        };
        operand.effect = value.effect;
        operand.stored = Some(class);
        operand
    }

    /// Store an integer value in a raw-bits cell. C's unsigned conversion is
    /// modulo 2^N, but a folded out-of-range value is rejected at emission time rather
    /// than silently masked. Dynamic values cast without an additional range check.
    /// `value` must have an integer carrier. Records the bits class in `stored`, retains
    /// its constant and effects, and drops the speculative form; requests no support.
    pub(super) fn store_bits(value: &Operand, width: BitsWidth) -> Result<Operand, CodegenError> {
        let class = Ty::Bits(width);
        let (low, high) = int_width_of_bits(width).range();
        if value
            .constant
            .is_some_and(|constant| !(low..=high).contains(&constant))
        {
            return Err(unsupported("bits value outside its width"));
        }
        let cell = int_width_of_bits(width).c_type();
        let mut operand = Operand::new(format!("(({cell})({}))", value.text), Value::from(class));
        operand.constant = value.constant;
        operand.effect = value.effect;
        operand.stored = Some(class);
        Ok(operand)
    }

    /// A store into a modular or saturating word: the helper reduces modulo
    /// 2^W or clamps, then the value widens to the class's read form.
    /// The caller must supply an integer carrier, a matching modular/saturating `class`
    /// and `width`, and `kind` equal to `wrapping` or `saturating` for the helper name.
    /// Records the class in `stored` but drops folding and speculative metadata. The
    /// reduction itself is total; evaluating the input may still trap.
    pub(crate) fn store_word(
        &mut self,
        value: &Operand,
        class: Ty,
        kind: &str,
        width: IntWidth,
    ) -> Operand {
        self.support.need_ints();
        let call = format!("faber_store_{kind}_{}({})", width.marker(), value.text);
        let mut operand = if width == IntWidth::U64 {
            Operand::new(format!("((faber_i128){call})"), Value::Exact)
        } else {
            Operand::new(format!("((int64_t){call})"), Value::Int)
        };
        operand.effect = value.effect;
        operand.stored = Some(class);
        operand
    }

    /// Apply the destination's store policy and verify the resulting read carrier.
    /// Binding and aggregate writes share this gate so no place skips narrowing.
    pub(crate) fn store_value(
        &mut self,
        value: Operand,
        class: Ty,
    ) -> Result<Operand, CodegenError> {
        let value = self.settle(value, class)?;
        if value.value != Value::from(class) {
            return Err(unsupported("value stored without a store check"));
        }
        Ok(value)
    }

    /// Reconcile a value with a destination class when no explicit store node did so.
    ///
    /// Integer fit checks use the inferred-overflow helpers rather than a named store;
    /// words normalize, bits cast, optional payloads recursively settle, and float widths
    /// cast. Already-stored classes can skip repeated checks. The decimal fallback assumes
    /// an integer source and builds a scale-zero pair before storing it at scale eight.
    ///
    /// This is not a general type validator: unmatched carriers may pass through, so the
    /// caller must still compare the returned `value` tag with `Value::from(class)`.
    ///
    /// # Errors
    /// Rejects any exact constant on the `int` fit path and out-of-range bits constants;
    /// recursive optional settling can propagate the same errors. Dynamic fit failures
    /// become runtime traps rather than emission errors.
    pub(crate) fn settle(&mut self, value: Operand, class: Ty) -> Result<Operand, CodegenError> {
        if value.value == Value::BigInt {
            match class {
                Ty::Modular(width) => {
                    self.support.need(Helper::BigInt);
                    let reduced = Operand::new(
                        format!("faber_magnus_mod({}, {})", value.text, width.bits()),
                        Value::Exact,
                    )
                    .with_effect(value.effect);
                    return self.settle(reduced, class);
                }
                Ty::Saturating(width) => {
                    self.support.need(Helper::BigInt);
                    let (low, high) = width.range();
                    let clamped = Operand::new(
                        format!(
                            "faber_magnus_clamp({}, {}, {})",
                            value.text,
                            crate::conversio::bound_text(low),
                            crate::conversio::bound_text(high)
                        ),
                        Value::Exact,
                    )
                    .with_effect(value.effect);
                    return self.settle(clamped, class);
                }
                Ty::Int | Ty::Sized(_) | Ty::Bits(_) => {
                    let exact = self.magnus_exact(&value);
                    return self.settle(exact, class);
                }
                _ => {}
            }
        }
        match class {
            Ty::WideInt if value.value == Value::Int => {
                let mut exact = Operand::new(format!("((faber_i128){})", value.text), Value::Exact)
                    .with_effect(value.effect);
                exact.constant = value.constant;
                Ok(exact)
            }
            Ty::WideInt if value.value == Value::Exact => Ok(value),
            Ty::Int => self.fit(value),
            // An `ascii<1>` operand (including a bare `'x'` literal typed that way)
            // is one scalar text; the `char` cell holds its code point.
            Ty::Char if value.value == Value::Text => {
                self.support.need(Helper::TextRead);
                Ok(
                    Operand::new(format!("faber_text_char({}, 0)", value.text), Value::Int)
                        .with_effect(value.effect),
                )
            }
            Ty::BigInt if value.value == Value::BigInt => Ok(value),
            Ty::BigInt if matches!(value.value, Value::Int | Value::Exact) => {
                let text = self.magnus_value(&value);
                Ok(Operand::new(text, Value::BigInt).with_effect(value.effect))
            }
            Ty::Sized(width) => {
                let integer = matches!(value.value, Value::Int | Value::Exact);
                let (low, high) = width.range();
                let proved = value.stored == Some(class)
                    || value.constant.is_some_and(|c| (low..=high).contains(&c));
                if !integer {
                    return Ok(value);
                }
                if proved {
                    // A `u64` cell reads as an exact value (`Value::Exact`); a
                    // proved in-range constant that never went through a store
                    // arrives as an `int64_t` value, so it is wrapped here.
                    if width == IntWidth::U64 && value.value == Value::Int {
                        let mut operand =
                            Operand::new(format!("((faber_i128){})", value.text), Value::Exact);
                        operand.constant = value.constant;
                        operand.effect = value.effect;
                        operand.stored = Some(class);
                        return Ok(operand);
                    }
                    return Ok(value);
                }
                self.support.need(Helper::SizedStore);
                let call = format!("faber_fit_{}({})", width.marker(), value.text);
                let mut operand = if width == IntWidth::U64 {
                    Operand::new(format!("((faber_i128){call})"), Value::Exact)
                } else {
                    Operand::new(format!("((int64_t){call})"), Value::Int)
                };
                operand.effect = value.effect;
                operand.stored = Some(class);
                Ok(operand)
            }
            Ty::Opt(Inner::Sized(dst)) if value.value == Value::Opt(Inner::Saturating(dst)) => {
                let mut value = value;
                value.value = Value::Opt(Inner::Sized(dst));
                value.stored = Some(class);
                Ok(value)
            }
            Ty::Opt(inner) if value.value != Value::Opt(inner) => {
                let value = self.settle(value, inner.ty())?;
                if value.value == Value::from(inner.ty()) {
                    Ok(self.some_value(&value, inner))
                } else {
                    Ok(value)
                }
            }
            // A raw integer reaching a decimal cell (typecheck inserted no
            // store): wrap it at scale 0 and round it like the store would.
            Ty::Decimal if value.value != Value::Decimal => {
                self.support.need(Helper::Decimal);
                let pair = Operand::new(
                    format!("faber_dec_int((faber_i128){})", value.text),
                    Value::Decimal,
                )
                .with_effect(value.effect);
                let stored = format!("faber_dec_of(faber_dec_store({}, \"\", \"\"))", pair.text);
                let mut operand = Operand::new(stored, Value::Decimal).with_effect(value.effect);
                operand.stored = Some(Ty::Decimal);
                Ok(operand)
            }
            Ty::Bits(width) => {
                if !matches!(value.value, Value::Int | Value::Exact) || value.stored == Some(class)
                {
                    return Ok(value);
                }
                Self::store_bits(&value, width)
            }
            Ty::Modular(width) => {
                if value.stored == Some(class) || !matches!(value.value, Value::Int | Value::Exact)
                {
                    return Ok(value);
                }
                Ok(self.store_word(&value, class, "wrapping", width))
            }
            Ty::Saturating(width) => {
                if value.stored == Some(class) || !matches!(value.value, Value::Int | Value::Exact)
                {
                    return Ok(value);
                }
                Ok(self.store_word(&value, class, "saturating", width))
            }
            // A store across the two float widths is the C cast.
            Ty::Float32 => match value.value {
                Value::Float => Ok(Operand::new(
                    format!("((float){})", value.text),
                    Value::Float32,
                )
                .with_effect(value.effect)),
                _ => Ok(value),
            },
            Ty::Float => match value.value {
                Value::Float32 => Ok(Operand::new(
                    format!("((double){})", value.text),
                    Value::Float,
                )
                .with_effect(value.effect)),
                _ => Ok(value),
            },
            Ty::Record(target_id) => self.settle_record(value, target_id),
            Ty::Func(target_id) => {
                if let Value::Func(source_id) = value.value
                    && source_id != target_id
                    && self.func_code_type(source_id)? == self.func_code_type(target_id)?
                {
                    return Ok(
                        Operand::new(value.text, Value::Func(target_id)).with_effect(value.effect)
                    );
                }
                Ok(value)
            }
            _ => Ok(value),
        }
    }

    /// Construct the runtime store label using source names from the matching interner.
    /// A missing slot name, or a kind without a named form, uses `store_kind_phrase`.
    pub(super) fn store_position(&self, site: &HirStoreSite) -> String {
        let slot = site.slot.map(|slot| self.names.resolve_symbol(slot));
        match (site.kind, slot) {
            (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
            (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
            (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
            (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
            (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
            (kind, _) => store_kind_phrase(kind).to_owned(),
        }
    }
}
