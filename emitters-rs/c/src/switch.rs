//! Statement-position pattern dispatch over analyzed HIR scrutinees.
//!
//! `stmt.rs` delegates `Discerne` here; expression-position dispatch is not owned
//! by this module. Analysis must already have checked pattern structure and variant
//! payload arity: these routines are subset checks, not a complete HIR validator.
//! Scrutinee expressions, arm patterns, and their definition/type IDs must use the
//! emitter's module catalogs and arenas. Scrutinees are evaluated once in source
//! order into temporaries before any arm tests. Binding declarations
//! appear only in their selected branch; the emitter's local table retains them by
//! module-unique definition ID as bodies are emitted. Tests precede bindings so
//! variant payload fields are read only after the tag matches.
//!
//! The default shape is a first-match `if`/`else if` chain. A conservative plan can
//! select a C `switch` for one integer subject with disjoint literal labels and an
//! optional final catch-all. Any source break found anywhere in an arm retains the
//! chain, preventing C's switch from capturing a break meant for another scope.
//! Selecting a switch permits, but does not guarantee, a host-compiler jump table.
//!
//! Unsupported patterns, class mismatches, and missing catalog entries return named
//! `CodegenError` values. Failure leaves partial source/state; the enclosing emission
//! must discard it. This module claims names and requests runtime/literal support
//! but performs no file I/O or tool execution. `expr.rs` owns operand evaluation,
//! `enumeration.rs` the variant catalog, and `stmt.rs` arm bodies and exit targets.

use crate::Emitter;
use crate::Local;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::ty::Ty;
use handroll::FxHashSet;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::visit::{HirVisitor, walk_stmt};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirLiteral, HirMatchArm, HirPattern, HirStatement,
    HirStatementKind,
};
use radix_lexer::Symbol;

/// One evaluated scrutinee, held for reuse by every arm test and binding.
struct Subject {
    /// C temporary expression; truth operands include their own parentheses.
    name: String,
    /// Expression carrier used to choose literal comparisons.
    value: Value,
    /// Storage class used when a pattern binds the entire subject.
    ty: Ty,
}

/// One arm's conjunction of tests and the bindings performed only after success.
struct Arm {
    /// Parenthesized test expressions; an empty vector means an unconditional match.
    tests: Vec<String>,
    /// Ordered declarations for the selected arm, possibly empty.
    binds: Vec<Bind>,
}

/// A pending arm-local binding, without evaluating its source expression yet.
struct Bind {
    /// Module-local HIR definition used for subsequent body reads.
    def_id: DefId,
    /// Source symbol resolved through the emitter's interner/name catalog.
    name: Symbol,
    /// Stored class of the new binding, already determined from the subject or field.
    ty: Ty,
    /// C read expression, either a held subject or one of its variant fields.
    text: String,
}

impl Emitter<'_> {
    /// Append a scoped first-match dispatch, evaluating all scrutinees before testing.
    ///
    /// Exact integer subjects must fit the ordinary integer carrier. Each planned
    /// arm must have one pattern per subject; arm order is significant, and the
    /// if-chain stops emitting after an unconditional arm. An empty arm list still
    /// evaluates and holds the subjects, then executes no body. Bodies are emitted
    /// for effect, with no result storage for the dispatch as a whole. There is no
    /// generated fallback trap when no arm matches; exhaustiveness is not checked
    /// here. On success indentation depth is restored, while names, bindings, and
    /// support requests remain registered for the rest of the emission pass.
    ///
    /// # Errors
    /// Rejects subjects without a supported class, malformed reached-arm counts,
    /// unsupported patterns, and catalog/class mismatches. Propagates operand,
    /// temporary-binding, and arm-body failures; no rollback is provided. A dynamic
    /// exact subject is narrowed by a runtime fit check; an exact constant beyond
    /// signed 64 bits is rejected during emission instead.
    ///
    /// # Panics
    /// Type and symbol lookups can panic if HIR IDs do not match the emitter's arenas.
    pub(crate) fn switch(
        &mut self,
        out: &mut String,
        scrutinees: &[HirExpression],
        arms: &[HirMatchArm],
    ) -> Result<(), CodegenError> {
        self.line(out, "{");
        self.depth += 1;
        let mut subjects = Vec::with_capacity(scrutinees.len());
        for scrutinee in scrutinees {
            let mut operand = self.expr(scrutinee)?;
            if operand.value == Value::Exact {
                operand = self.fit(operand)?;
            }
            let ty = match operand.value {
                Value::Int => Ty::Int,
                Value::Text => Ty::Text,
                Value::Dynamic => return Err(not_yet("switch over a valor value")),
                Value::Regex => return Err(not_yet("switch over a regex value")),
                Value::Match => return Err(not_yet("switch over a regex match value")),
                Value::Truth => Ty::Bool,
                Value::Float => Ty::Float,
                Value::Float32 => Ty::Float32,
                Value::Decimal => Ty::Decimal,
                Value::List(elem) => Ty::List(elem),
                Value::Set(elem) => Ty::Set(elem),
                Value::Map(k, v) => Ty::Map(k, v),
                Value::Class(def_id) => Ty::Class(def_id),
                Value::Record(_) => return Err(not_yet("switch over a structural record")),
                Value::Range => return Err(not_yet("switch over a range value")),
                Value::Opt(inner) => Ty::Opt(inner),
                Value::Tensor(_) => {
                    return Err(not_yet("switch over a tensor value"));
                }
                Value::Vector(_, _) => {
                    return Err(not_yet("switch over a vector value"));
                }
                Value::Matrix(_, _, _) => {
                    return Err(not_yet("switch over a matrix value"));
                }
                Value::Exact | Value::Void | Value::None => {
                    return Err(unsupported("switch over a value with no class"));
                }
                Value::BigInt => return Err(not_yet("switch over an inf value")),
                Value::Func(_) => {
                    return Err(not_yet("switch over a function value"));
                }
            };
            let value = operand.value;
            // Holding even a plain path snapshots it before later scrutinees run;
            // arm tests and payload bindings must all observe that same value.
            let declaration = self.bind(&mut operand)?;
            self.line(out, declaration.trim_end());
            subjects.push(Subject {
                name: operand.text,
                value,
                ty,
            });
        }
        let plans = jump_table_plan(&subjects, arms);
        let mut opened = false;
        if let Some(plans) = &plans {
            self.jump_table(out, &subjects, arms, plans)?;
            opened = true;
        }
        if !opened {
            for arm in arms {
                let plan = self.plan_arm(&subjects, &arm.patterns)?;
                let always = plan.tests.is_empty();
                if always {
                    self.line(out, if opened { "} else {" } else { "{" });
                } else {
                    // Each test carries its own parentheses; a lone one is the
                    // condition as it stands (a second pair trips clang's
                    // `-Wparentheses-equality`), several are joined and wrapped.
                    let test = match plan.tests.as_slice() {
                        [only] => only.clone(),
                        many => format!("({})", many.join(" && ")),
                    };
                    let head = if opened { "} else if" } else { "if" };
                    self.line(out, &format!("{head} {test} {{"));
                }
                opened = true;
                self.depth += 1;
                for bind in &plan.binds {
                    self.bind_subject(out, bind)?;
                }
                self.depth -= 1;
                if let HirExpressionKind::Block(block) = &arm.body.kind {
                    self.block(out, block)?;
                } else {
                    self.depth += 1;
                    let result = self.expr_statement(out, &arm.body);
                    self.depth -= 1;
                    result?;
                }
                if always {
                    break;
                }
            }
        }
        if opened {
            self.line(out, "}");
        }
        self.depth -= 1;
        self.line(out, "}");
        Ok(())
    }

    /// Emit a previously selected integer dispatch plan as C case groups.
    ///
    /// Requires the one-subject, aligned-plan invariants of `jump_table_plan`;
    /// direct indexing would panic for an empty subject slice. Arm bindings are
    /// recomputed through `plan_arm`, so the optimization does not bypass pattern
    /// validation. Each group adds a C break to prevent fallthrough; source breaks
    /// must already have been excluded by the planner. Leaves the switch's final
    /// closing brace to `switch`, just as the if-chain path does.
    ///
    /// # Errors
    /// Propagates pattern, label, binding, and body rejections. A `Cases::Other`
    /// entry is a planner/caller mismatch and returns a named rejection.
    fn jump_table(
        &mut self,
        out: &mut String,
        subjects: &[Subject],
        arms: &[HirMatchArm],
        plans: &[Cases],
    ) -> Result<(), CodegenError> {
        self.line(out, &format!("switch ({}) {{", subjects[0].name));
        self.depth += 1;
        for (arm, plan) in arms.iter().zip(plans) {
            let planned = self.plan_arm(subjects, &arm.patterns)?;
            match plan {
                Cases::Labels(values) => {
                    let labels = values
                        .iter()
                        .map(|value| Ok(self.int(*value)?.text))
                        .collect::<Result<Vec<_>, CodegenError>>()?;
                    if let [only] = labels.as_slice() {
                        self.line(out, &format!("case {only}: {{"));
                    } else {
                        for label in &labels {
                            self.line(out, &format!("case {label}:"));
                        }
                        self.line(out, "{{");
                    }
                }
                Cases::Default => self.line(out, "default: {"),
                Cases::Other => {
                    return Err(unsupported("jump-table plan over an unlabelled arm"));
                }
            }
            self.depth += 1;
            for bind in &planned.binds {
                self.bind_subject(out, bind)?;
            }
            self.depth -= 1;
            if let HirExpressionKind::Block(block) = &arm.body.kind {
                self.block(out, block)?;
            } else {
                self.depth += 1;
                let result = self.expr_statement(out, &arm.body);
                self.depth -= 1;
                result?;
            }
            self.line(out, "} break;");
        }
        self.depth -= 1;
        Ok(())
    }

    /// Check subject/pattern arity and build one arm's conjunction and pending binds.
    ///
    /// This plans tests but writes no branch or declarations. Recursive pattern
    /// emission can still request literal/runtime support before a later failure.
    fn plan_arm(
        &mut self,
        subjects: &[Subject],
        patterns: &[HirPattern],
    ) -> Result<Arm, CodegenError> {
        if patterns.len() != subjects.len() {
            return Err(unsupported("switch arm with a pattern count that differs"));
        }
        let mut arm = Arm {
            tests: Vec::new(),
            binds: Vec::new(),
        };
        for (subject, pattern) in subjects.iter().zip(patterns) {
            self.pattern(subject, pattern, &mut arm)?;
        }
        Ok(arm)
    }

    /// Add one subject-pattern's tests and bindings to an arm plan.
    ///
    /// Aliases record a binding of the whole subject before testing the inner
    /// pattern; no binding is executed until the completed arm test succeeds.
    /// Or-patterns combine alternative conjunctions but reject a visited alternative
    /// that binds a name. A test-free alternative makes the or-pattern unconditional
    /// and stops the scan, so later alternatives are not validated here.
    /// Type-test patterns are refused. Callers must supply nonempty alternative
    /// lists; this helper does not validate that structural invariant.
    fn pattern(
        &mut self,
        subject: &Subject,
        pattern: &HirPattern,
        arm: &mut Arm,
    ) -> Result<(), CodegenError> {
        match pattern {
            HirPattern::Wildcard => Ok(()),
            HirPattern::Binding(def_id, name) => {
                arm.binds.push(Bind {
                    def_id: *def_id,
                    name: *name,
                    ty: subject.ty,
                    text: subject.name.clone(),
                });
                Ok(())
            }
            HirPattern::Alias(def_id, name, inner) => {
                arm.binds.push(Bind {
                    def_id: *def_id,
                    name: *name,
                    ty: subject.ty,
                    text: subject.name.clone(),
                });
                self.pattern(subject, inner, arm)
            }
            HirPattern::Literal(literal) => {
                let test = self.literal_test(subject, literal, false)?;
                arm.tests.push(test);
                Ok(())
            }
            HirPattern::NegatedLiteral(literal) => {
                let test = self.literal_test(subject, literal, true)?;
                arm.tests.push(test);
                Ok(())
            }
            HirPattern::Or(alternatives) => {
                let mut tests = Vec::with_capacity(alternatives.len());
                for alternative in alternatives {
                    let mut inner = Arm {
                        tests: Vec::new(),
                        binds: Vec::new(),
                    };
                    self.pattern(subject, alternative, &mut inner)?;
                    if !inner.binds.is_empty() {
                        return Err(not_yet("alternative pattern that binds a name"));
                    }
                    // An alternative that matches everything makes the whole
                    // pattern match everything.
                    if inner.tests.is_empty() {
                        return Ok(());
                    }
                    tests.push(inner.tests.join(" && "));
                }
                arm.tests.push(format!("({})", tests.join(" || ")));
                Ok(())
            }
            HirPattern::Variant(def_id, parts) => {
                self.variant_pattern(subject, *def_id, parts, arm)
            }
            HirPattern::TypeTest { .. } => Err(not_yet("type-test pattern")),
            HirPattern::Family { .. } => Err(not_yet("family pattern")),
        }
    }

    /// Format a parenthesized literal comparison appropriate to the subject carrier.
    ///
    /// Text uses decoded literal bytes and `strcmp`, not pointer identity. Numeric
    /// negation changes the literal's sign, not equality into inequality. Integer,
    /// text, truth, binary64, and binary32 matches are implemented; other pairings
    /// return a class-mismatch rejection.
    fn literal_test(
        &mut self,
        subject: &Subject,
        literal: &HirLiteral,
        negated: bool,
    ) -> Result<String, CodegenError> {
        let name = &subject.name;
        match (subject.value, literal) {
            (Value::Int, HirLiteral::Int(value) | HirLiteral::IntText { value, .. }) => {
                let value = i128::from(*value);
                let operand = self.int(if negated { -value } else { value })?;
                Ok(format!("({name} == {})", operand.text))
            }
            (Value::Text, HirLiteral::String(symbol)) if !negated => {
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                let text = self.text_literal(&decoded)?;
                self.support.need_stdio();
                Ok(format!("(strcmp({name}, {text}) == 0)"))
            }
            (Value::Truth, HirLiteral::Bool(value)) if !negated => Ok(format!(
                "({name} == {})",
                if *value { "(1)" } else { "(0)" }
            )),
            (Value::Float, HirLiteral::Infinity) => {
                let operand: Operand = self.float_literal(if negated {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                });
                Ok(format!("({name} == {})", operand.text))
            }
            (Value::Float, HirLiteral::NaN) => {
                let operand: Operand = self.float_literal(f64::NAN);
                Ok(format!("({name} == {})", operand.text))
            }
            (Value::Float32, HirLiteral::Infinity) => {
                let operand: Operand = self.float_literal32(if negated {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                });
                Ok(format!("({name} == {})", operand.text))
            }
            (Value::Float32, HirLiteral::NaN) => {
                let operand: Operand = self.float_literal32(f32::NAN);
                Ok(format!("({name} == {})", operand.text))
            }
            (Value::Float, HirLiteral::Float(value) | HirLiteral::FloatText { value, .. }) => {
                let operand: Operand = self.float_literal(if negated { -value } else { *value });
                Ok(format!("({name} == {})", operand.text))
            }
            (Value::Float32, HirLiteral::Float(value) | HirLiteral::FloatText { value, .. }) => {
                #[expect(clippy::cast_possible_truncation)]
                let operand: Operand = self.float_literal32(if negated {
                    -*value as f32
                } else {
                    *value as f32
                });
                Ok(format!("({name} == {})", operand.text))
            }
            _ => Err(unsupported("pattern literal of a different class")),
        }
    }

    /// Claim an immutable arm-local declaration and register it for body reads.
    ///
    /// Requires the binding definition in the name catalog. Pointer classes copy
    /// the pointer, not the object. Constant propagation is deliberately absent:
    /// the source is a subject temporary or a payload read, not a folded initializer.
    fn bind_subject(&mut self, out: &mut String, bind: &Bind) -> Result<(), CodegenError> {
        let (def_id, name) = (bind.def_id, bind.name);
        let Some(kind) = self.names.binding_kind(def_id) else {
            return Err(unsupported(
                "pattern binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(name);
        let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
        self.need_class(bind.ty);
        let declaration = self.declare(bind.ty, &c_name, false)?;
        self.line(out, &format!("{declaration} = {};", bind.text));
        self.locals.insert(
            def_id,
            Local {
                name: c_name,
                ty: bind.ty,
                constant: None,
            },
        );
        Ok(())
    }

    /// Add a variant tag test and pending bindings for its positional payload fields.
    ///
    /// Requires the pattern's variant to resolve in the current enum catalog and
    /// the subject to have that enum's genus class. Only wildcard and binding
    /// subpatterns are supported. Payload arity is an upstream obligation: this
    /// helper zips parts with fields without checking their lengths.
    fn variant_pattern(
        &mut self,
        subject: &Subject,
        def_id: DefId,
        parts: &[HirPattern],
        arm: &mut Arm,
    ) -> Result<(), CodegenError> {
        let Some((enum_def, variant)) = self.variant(def_id) else {
            return Err(unsupported(
                "variant pattern of a name that is not a variant",
            ));
        };
        if subject.value != Value::Class(enum_def) {
            return Err(unsupported("variant pattern over a different value class"));
        }
        let (tag, fields) = (variant.tag, variant.fields.clone());
        arm.tests.push(format!("({}->tag == {tag})", subject.name));
        for (part, field) in parts.iter().zip(&fields) {
            match part {
                HirPattern::Wildcard => {}
                HirPattern::Binding(def_id, name) => arm.binds.push(Bind {
                    def_id: *def_id,
                    name: *name,
                    ty: field.ty,
                    text: format!("{}->{}", subject.name, field.c_name),
                }),
                _ => return Err(not_yet("nested pattern inside a variant pattern")),
            }
        }
        Ok(())
    }
}

/// What one arm contributes to a C `switch` over one integer subject.
enum Cases {
    /// The integer literals the arm matches, one `case` label each.
    Labels(Vec<i128>),
    /// The arm matches everything: the `default` label.
    Default,
    /// A pattern the switch cannot express; the arm keeps the if-chain.
    Other,
}

/// Select C-switch labels only when they preserve first-match and break semantics.
///
/// `Some` is an arm-aligned plan for exactly one integer subject and nonempty arms.
/// Labels must fit signed 64 bits and be disjoint across arms; duplicates within
/// an arm are harmless and deduplicated. A default must be final and follow at
/// least one label. `None` means use the if-chain, not that the HIR is unsupported.
/// This probe has no emitter effects and does not replace full pattern validation.
fn jump_table_plan(subjects: &[Subject], arms: &[HirMatchArm]) -> Option<Vec<Cases>> {
    let [subject] = subjects else {
        return None;
    };
    if subject.value != Value::Int || arms.is_empty() {
        return None;
    }
    let mut plans = Vec::with_capacity(arms.len());
    let mut seen: FxHashSet<i128> = FxHashSet::default();
    for (index, arm) in arms.iter().enumerate() {
        let mut plan = match arm.patterns.as_slice() {
            [pattern] => case_plan(subject, pattern),
            _ => Cases::Other,
        };
        match &mut plan {
            Cases::Labels(values) => {
                values.sort_unstable();
                values.dedup();
                if values.iter().any(|label| !seen.insert(*label)) {
                    return None;
                }
            }
            // The catch-all swallows every later arm in Faber, so it is only
            // a `default` when it is the last arm; otherwise those arms are
            // dead in Faber and reachable in C.
            Cases::Default if index + 1 == arms.len() && !seen.is_empty() => {}
            Cases::Default | Cases::Other => return None,
        }
        plans.push(plan);
    }
    for arm in arms {
        let mut finder = BreakFinder { found: false };
        finder.visit_expr(&arm.body);
        if finder.found {
            return None;
        }
    }
    Some(plans)
}

/// Classify one pattern for an integer switch without changing emitter state.
///
/// Signed literal labels, label-only alternatives, and aliases around them are
/// considered; wildcard/binding patterns are catch-alls. Returning `Default` from
/// an or-pattern is only provisional: full planning still checks binding legality
/// in the alternatives it visits. An empty or-pattern also relies on upstream
/// rejection; it would produce an empty label group, not a valid dispatch plan.
fn case_plan(subject: &Subject, pattern: &HirPattern) -> Cases {
    let label = |magnitude: u64, negated: bool| {
        let value = i128::from(magnitude);
        let value = if negated { -value } else { value };
        // A label must name an `int64_t`; a wider literal keeps the chain,
        // whose test compares the subject against the exact value as before.
        i64::try_from(value).is_ok().then_some(value)
    };
    match (subject.value, pattern) {
        (
            Value::Int,
            HirPattern::Literal(
                HirLiteral::Int(magnitude)
                | HirLiteral::IntText {
                    value: magnitude, ..
                },
            ),
        ) => label(*magnitude, false).map_or(Cases::Other, |value| Cases::Labels(vec![value])),
        (
            Value::Int,
            HirPattern::NegatedLiteral(
                HirLiteral::Int(magnitude)
                | HirLiteral::IntText {
                    value: magnitude, ..
                },
            ),
        ) => label(*magnitude, true).map_or(Cases::Other, |value| Cases::Labels(vec![value])),
        (Value::Int, HirPattern::Or(alternatives)) => {
            let mut values = Vec::with_capacity(alternatives.len());
            for alternative in alternatives {
                match case_plan(subject, alternative) {
                    Cases::Labels(mut inner) => values.append(&mut inner),
                    Cases::Default => return Cases::Default,
                    Cases::Other => return Cases::Other,
                }
            }
            Cases::Labels(values)
        }
        // A binding or a wildcard matches everything; an alias binds and then
        // matches whatever remains.
        (_, HirPattern::Wildcard | HirPattern::Binding(..)) => Cases::Default,
        (_, HirPattern::Alias(_, _, inner)) => case_plan(subject, inner),
        (_, _) => Cases::Other,
    }
}

/// Conservative scan for any source break inside an arm expression.
///
/// Nested loops and breakable blocks are traversed too; the scan does not resolve
/// which target each break names. Refusing those cases costs an optimization but
/// avoids needing a second break-target analysis in the C-switch planner.
struct BreakFinder {
    /// Monotonic flag set on the first `Rumpe` statement; traversal still continues.
    found: bool,
}

impl HirVisitor for BreakFinder {
    /// Inspect this statement and keep walking through all nested HIR children.
    /// Using the shared walker covers breaks in nested expressions without a
    /// separate list of expression kinds in the optimization probe.
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if matches!(stmt.kind, HirStatementKind::Break(_)) {
            self.found = true;
        }
        walk_stmt(self, stmt);
    }
}
