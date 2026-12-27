//! Advisory W0072: a `for ∞` loop that is a bounded unit-step counter walk.
//!
//! Faber keeps `for ∞` for genuinely unbounded or variable-stride iteration;
//! a bounded range can be unrolled and spread across kernel thread lanes. This
//! pass recognizes the one shape whose rewrite is mechanical:
//!
//! ```text
//! mut int j ← start
//! for ∞ while j ≺ end {   // or ≼, or the mirrored/`until` spellings
//!     …                   // never writes `j` or `end`, never `continue`s
//!     j ↑                 // or `j ← j + 1`, as the last statement
//! }
//! ```
//!
//! and suggests `for range start ‥ end let j` (`…` for an inclusive end, and
//! `for exclusive end let j` / `for inclusive end let j` from a literal `0`)
//! spelled in the reader locale. The counter must be declared in the same
//! block as the loop, and the statements between the two must neither mention
//! the counter nor write a name the start reads. Start and end are limited to
//! integer literals, names, and `+`/`-` chains of those, so the suggestion is a
//! faithful rendering and the end is loop-invariant once the body writes none
//! of its names. Any other shape (a variable stride, a write elsewhere in the
//! body, a counter declared in an outer scope) stays silent.
//!
//! The pass reads typechecked HIR and never rewrites it. Write detection is
//! structural (assignment, `↑`/`↓`, `ref`, and `mut` argument positions), so
//! silence is not a proof that no loop could be bounded.

use crate::locale::LocalePack;
use crate::{
    Primitive, Resolver, SemanticError, SemanticErrorKind, SemanticParamMode, SymbolKind, Type,
    TypeId, TypeTable, error::WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind,
    HirIncDecOp, HirItemKind, HirLiteral, HirLoopGuard, HirLoopGuardPolarity, HirModule,
    HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Symbol};
use radix_types::NumericWidth;

/// Warn on every unit-step `for ∞` counter loop in `hir`.
///
/// `locale_pack` spells the suggested loop head in the reader locale; `None`
/// uses the canonical Latin keywords.
pub(crate) fn check(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
) -> Vec<SemanticError> {
    let mut pass = UnitStepLoops {
        hir,
        resolver,
        types,
        interner,
        locale_pack,
        method_index: None,
        names: FxHashMap::default(),
        findings: Vec::new(),
    };
    pass.visit_program(hir);
    pass.findings
}

struct UnitStepLoops<'a> {
    hir: &'a HirModule,
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    locale_pack: Option<&'a LocalePack>,
    method_index: Option<MethodIndex>,
    /// Declaration spellings, so start and end render back to source names.
    names: FxHashMap<DefId, Symbol>,
    findings: Vec<SemanticError>,
}

impl HirVisitor for UnitStepLoops<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        // Walk first so every local this block declares has a recorded name.
        walk_block(self, block);
        for (index, stmt) in block.statements.iter().enumerate() {
            if let Some(finding) = self.finding_at(&block.statements, index, stmt) {
                self.findings.push(finding);
            }
        }
    }

    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.insert(def_id, name);
    }
}

/// The bound a `for ∞` head guard places on its counter.
struct CounterBound<'h> {
    counter: DefId,
    end: &'h HirExpression,
    inclusive: bool,
}

impl UnitStepLoops<'_> {
    fn method_index(&mut self) -> &MethodIndex {
        self.method_index
            .get_or_insert_with(|| MethodIndex::build(self.hir, self.resolver))
    }

    /// Build the W0072 finding when `statements[index]` is a unit-step `for ∞`
    /// loop over a counter declared earlier in the same statement run.
    fn finding_at(
        &mut self,
        statements: &[HirStatement],
        index: usize,
        stmt: &HirStatement,
    ) -> Option<SemanticError> {
        let HirStatementKind::Expr(expr) = &stmt.kind else {
            return None;
        };
        let HirExpressionKind::For {
            coordinates,
            filum: None,
            binding,
            iter,
            guard_prelude_len: 0,
            guard: Some(guard),
            filter: None,
            body,
            ..
        } = &expr.kind
        else {
            return None;
        };
        // WHY: `for range` / `for inclusive` cannot carry `at [...]` coordinates.
        if !coordinates.is_empty() || !is_plain_unbounded_range(iter) {
            return None;
        }
        let bound = counter_bound(guard)?;
        let (decl_index, start) = self.counter_declaration(statements, index, bound.counter)?;
        let end_names = self.renderable_names(bound.end)?;
        let start_names = self.renderable_names(start)?;
        // WHY: the end may be a widened arithmetic result (`n - 1` is `i128`
        // under the host widening law), so only its shape is checked.
        if end_names.contains(&bound.counter) {
            return None;
        }

        let (last, rest) = body.statements.split_last()?;
        if body.expr.is_some() || !is_unit_increment(last, bound.counter) {
            return None;
        }
        let resolver = self.resolver;
        let types = self.types;
        let interner = self.interner;
        let locale_pack = self.locale_pack;
        let methods = self.method_index();
        let mut body_effects = Effects::new(resolver, types, interner, locale_pack, methods);
        for stmt in rest {
            body_effects.visit_stmt(stmt);
        }
        if body_effects.continues
            || body_effects.written.contains(&bound.counter)
            || body_effects.mentioned.contains(binding)
            || end_names
                .iter()
                .any(|name| body_effects.written.contains(name))
        {
            return None;
        }

        let mut between = Effects::new(resolver, types, interner, locale_pack, methods);
        for stmt in &statements[decl_index + 1..index] {
            between.visit_stmt(stmt);
        }
        if between.mentioned.contains(&bound.counter)
            || start_names
                .iter()
                .any(|name| between.written.contains(name))
        {
            return None;
        }

        let counter = self.interner.resolve(*self.names.get(&bound.counter)?);
        let suggestion = self.render_suggestion(counter, start, &bound)?;
        Some(
            SemanticError::from_id(
                DiagnosticId::UnitStepUnboundedLoop,
                SemanticErrorKind::Warning(WarningKind::UnitStepUnboundedLoop),
                stmt.span,
            )
            .with_arg("counter", counter)
            .with_arg("suggestion", suggestion),
        )
    }

    /// The initializer of the `mut` plain-`int` local `counter`, declared in
    /// `statements` before `loop_index`, with its statement index.
    fn counter_declaration<'s>(
        &self,
        statements: &'s [HirStatement],
        loop_index: usize,
        counter: DefId,
    ) -> Option<(usize, &'s HirExpression)> {
        statements[..loop_index]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, stmt)| match &stmt.kind {
                HirStatementKind::Local(local) if local.def_id == counter => {
                    let init = local.init.as_ref()?;
                    let ty = local.ty.or(init.ty)?;
                    (local.mutable && is_plain_int_counter(self.types, ty)).then_some((index, init))
                }
                _ => None,
            })
    }

    /// The names a start or end operand reads, or `None` when the operand is
    /// not an integer literal, a name, or a left-leaning `+`/`-` chain of those.
    fn renderable_names(&self, expr: &HirExpression) -> Option<Vec<DefId>> {
        let mut names = Vec::new();
        self.collect_renderable_names(expr, &mut names)?;
        Some(names)
    }

    fn collect_renderable_names(&self, expr: &HirExpression, names: &mut Vec<DefId>) -> Option<()> {
        match &peel_implicit(expr).kind {
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::IntText { .. }) => Some(()),
            HirExpressionKind::Path(def_id) if self.names.contains_key(def_id) => {
                names.push(*def_id);
                Some(())
            }
            HirExpressionKind::Binary(HirBinOp::Add | HirBinOp::Sub, lhs, rhs)
                if !matches!(peel_implicit(rhs).kind, HirExpressionKind::Binary(..)) =>
            {
                self.collect_renderable_names(lhs, names)?;
                self.collect_renderable_names(rhs, names)
            }
            _ => None,
        }
    }

    fn render_operand(&self, expr: &HirExpression) -> Option<String> {
        match &peel_implicit(expr).kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(value.to_string()),
            HirExpressionKind::Literal(HirLiteral::IntText { text, .. }) => {
                Some(self.interner.resolve(*text).to_owned())
            }
            HirExpressionKind::Path(def_id) => {
                Some(self.interner.resolve(*self.names.get(def_id)?).to_owned())
            }
            HirExpressionKind::Binary(op @ (HirBinOp::Add | HirBinOp::Sub), lhs, rhs) => {
                let glyph = if *op == HirBinOp::Add { "+" } else { "-" };
                Some(format!(
                    "{} {glyph} {}",
                    self.render_operand(lhs)?,
                    self.render_operand(rhs)?
                ))
            }
            _ => None,
        }
    }

    /// Render the bounded loop head in the reader locale: `for range s ‥ e let j`,
    /// or `for exclusive e let j` when the start is the literal `0`.
    fn render_suggestion(
        &self,
        counter: &str,
        start: &HirExpression,
        bound: &CounterBound<'_>,
    ) -> Option<String> {
        let loop_kw = self.keyword(radix_lexer::KeywordId::Itera);
        let let_kw = self.keyword(radix_lexer::KeywordId::Sit);
        let end = self.render_operand(bound.end)?;
        if matches!(
            peel_implicit(start).kind,
            HirExpressionKind::Literal(HirLiteral::Int(0))
        ) {
            let implied = self.keyword(if bound.inclusive {
                radix_lexer::KeywordId::Usque
            } else {
                radix_lexer::KeywordId::Ante
            });
            return Some(format!("{loop_kw} {implied} {end} {let_kw} {counter}"));
        }
        let from_kw = self.keyword(radix_lexer::KeywordId::Ab);
        let glyph = if bound.inclusive { "…" } else { "‥" };
        let start = self.render_operand(start)?;
        Some(format!(
            "{loop_kw} {from_kw} {start} {glyph} {end} {let_kw} {counter}"
        ))
    }

    fn keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let key = id.canonical_key();
        self.locale_pack
            .map_or(key, |pack| pack.contextual_keyword_surface(key))
    }
}

/// An ascending `∞` head with no authored step.
fn is_plain_unbounded_range(iter: &HirExpression) -> bool {
    matches!(
        &iter.kind,
        HirExpressionKind::Range { end, step: None, .. }
            if radix_hir::unbounded_range_direction(end)
                == Some(radix_hir::HirUnboundedRangeDirection::Ascending)
    )
}

/// Normalize `while j ≺ e` / `while j ≼ e` and their mirrored and `until`
/// spellings to the counter, its end, and whether the end is inclusive.
fn counter_bound(guard: &HirLoopGuard) -> Option<CounterBound<'_>> {
    let HirExpressionKind::Binary(op, lhs, rhs) = &peel_implicit(&guard.cond).kind else {
        return None;
    };
    // Each arm: (counter on the left, inclusive end) for `while`.
    let (counter_left, inclusive) = match (guard.polarity, op) {
        (HirLoopGuardPolarity::While, HirBinOp::Lt)
        | (HirLoopGuardPolarity::Until, HirBinOp::GtEq) => (true, false),
        (HirLoopGuardPolarity::While, HirBinOp::LtEq)
        | (HirLoopGuardPolarity::Until, HirBinOp::Gt) => (true, true),
        (HirLoopGuardPolarity::While, HirBinOp::Gt)
        | (HirLoopGuardPolarity::Until, HirBinOp::LtEq) => (false, false),
        (HirLoopGuardPolarity::While, HirBinOp::GtEq)
        | (HirLoopGuardPolarity::Until, HirBinOp::Lt) => (false, true),
        _ => return None,
    };
    let (counter, end) = if counter_left { (lhs, rhs) } else { (rhs, lhs) };
    let HirExpressionKind::Path(counter) = peel_implicit(counter).kind else {
        return None;
    };
    Some(CounterBound {
        counter,
        end,
        inclusive,
    })
}

/// `j ↑` or `j ← j + 1` (either operand order).
fn is_unit_increment(stmt: &HirStatement, counter: DefId) -> bool {
    let is_counter = |expr: &HirExpression| matches!(peel_implicit(expr).kind, HirExpressionKind::Path(id) if id == counter);
    let is_one = |expr: &HirExpression| {
        matches!(
            peel_implicit(expr).kind,
            HirExpressionKind::Literal(HirLiteral::Int(1) | HirLiteral::IntText { value: 1, .. })
        )
    };
    match &stmt.kind {
        HirStatementKind::IncDec(inc_dec) => {
            inc_dec.op == HirIncDecOp::Inc && is_counter(&inc_dec.target)
        }
        HirStatementKind::Expr(expr) => match &expr.kind {
            HirExpressionKind::Assign(target, value) if is_counter(target) => matches!(
                &peel_implicit(value).kind,
                HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs)
                    if (is_counter(lhs) && is_one(rhs)) || (is_one(lhs) && is_counter(rhs))
            ),
            _ => false,
        },
        _ => false,
    }
}

/// Whether `ty` is plain `int` (`Primitive::Int`, `Primitive::Signed`, or
/// `NumericWidth::I64`, following aliases), whose binding type and overflow
/// semantics are preserved by `for range` / `for inclusive`.
fn is_plain_int_counter(types: &TypeTable, ty: TypeId) -> bool {
    let mut current = ty;
    let mut seen = FxHashSet::default();
    while let Type::Alias(_, inner) = types.get(current) {
        if !seen.insert(current) {
            return false;
        }
        current = *inner;
    }
    matches!(
        types.get(current),
        Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
    )
}

/// Per-argument `mut` parameter flags for struct/interface methods and callable
/// struct fields, covering both local declarations and imported file interfaces.
struct MethodIndex {
    methods: FxHashMap<(DefId, Symbol), Vec<bool>>,
    callable_fields: FxHashMap<(DefId, Symbol), TypeId>,
}

enum MethodCallParams {
    Resolved(Vec<bool>),
    KnownIntrinsic,
    Unknown,
}

impl MethodIndex {
    fn build(hir: &HirModule, resolver: &Resolver) -> Self {
        let mut methods = FxHashMap::default();
        let mut callable_fields = FxHashMap::default();

        for (struct_def, fields, imported_methods, _) in resolver.imported_file_structs() {
            for field in fields {
                callable_fields.insert((struct_def, field.name), field.ty);
            }
            for method in imported_methods {
                let flags: Vec<bool> = method
                    .sig
                    .params
                    .iter()
                    .map(|param| param.mode == SemanticParamMode::MutRef)
                    .collect();
                methods.insert((struct_def, method.surface_name), flags.clone());
                methods.insert((struct_def, method.name), flags);
            }
        }
        for (iface_def, imported_methods) in resolver.imported_file_interfaces() {
            for method in imported_methods {
                let flags: Vec<bool> = method
                    .sig
                    .params
                    .iter()
                    .map(|param| param.mode == SemanticParamMode::MutRef)
                    .collect();
                methods.insert((iface_def, method.surface_name), flags.clone());
                methods.insert((iface_def, method.name), flags);
            }
        }

        // Local declarations overwrite imported entries if they share a key.
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(strukt) => {
                    for field in &strukt.fields {
                        callable_fields.insert((item.def_id, field.name), field.ty);
                    }
                    for method in &strukt.methods {
                        let flags = method
                            .func
                            .params
                            .iter()
                            .map(|param| param.mode == HirParamMode::Mut)
                            .collect();
                        methods.insert((item.def_id, method.func.name), flags);
                    }
                }
                HirItemKind::Interface(iface) => {
                    for method in &iface.methods {
                        let flags = method
                            .params
                            .iter()
                            .map(|param| param.mode == HirParamMode::Mut)
                            .collect();
                        methods.insert((item.def_id, method.name), flags);
                    }
                }
                _ => {}
            }
        }

        Self {
            methods,
            callable_fields,
        }
    }

    fn resolve_call(
        &self,
        resolver: &Resolver,
        types: &TypeTable,
        interner: &Interner,
        locale_pack: Option<&LocalePack>,
        receiver: &HirExpression,
        method: Symbol,
        arg_count: usize,
    ) -> MethodCallParams {
        if let HirExpressionKind::Path(def_id) = &receiver.kind
            && let Some(sym) = resolver.get_symbol(*def_id)
            && sym.kind == SymbolKind::Module
        {
            return match resolver.namespace_file_function_canonical(sym.name, method) {
                Some(sig) => MethodCallParams::Resolved(
                    sig.params
                        .iter()
                        .map(|param| param.mode == SemanticParamMode::MutRef)
                        .collect(),
                ),
                None => MethodCallParams::Unknown,
            };
        }
        let Some(receiver_ty) = receiver.ty else {
            return MethodCallParams::Unknown;
        };
        let mut seen = FxHashSet::default();
        if let Some(flags) = self.resolve_type_method(types, receiver_ty, method, &mut seen) {
            return MethodCallParams::Resolved(flags);
        }
        if is_known_intrinsic_method(types, interner, locale_pack, receiver_ty, method, arg_count) {
            return MethodCallParams::KnownIntrinsic;
        }
        MethodCallParams::Unknown
    }

    fn resolve_type_method(
        &self,
        types: &TypeTable,
        ty: TypeId,
        method: Symbol,
        seen: &mut FxHashSet<TypeId>,
    ) -> Option<Vec<bool>> {
        if !seen.insert(ty) {
            return None;
        }
        match types.get(ty) {
            Type::Struct(def) => {
                if let Some(flags) = self.methods.get(&(*def, method)) {
                    return Some(flags.clone());
                }
                let field_ty = *self.callable_fields.get(&(*def, method))?;
                match types.get(field_ty) {
                    Type::Func(sig) => Some(
                        sig.params
                            .iter()
                            .map(|param| param.mode == SemanticParamMode::MutRef)
                            .collect(),
                    ),
                    _ => None,
                }
            }
            Type::Interface(def) => self.methods.get(&(*def, method)).cloned(),
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                self.resolve_type_method(types, *inner, method, seen)
            }
            Type::Applied(base, _) => self.resolve_type_method(types, *base, method, seen),
            Type::Union(members) => {
                let mut combined = Vec::new();
                for member in members {
                    let member_flags = self.resolve_type_method(types, *member, method, seen)?;
                    if combined.len() < member_flags.len() {
                        combined.resize(member_flags.len(), false);
                    }
                    for (slot, is_mut) in combined.iter_mut().zip(member_flags) {
                        *slot |= is_mut;
                    }
                }
                (!members.is_empty()).then_some(combined)
            }
            _ => None,
        }
    }
}

fn is_known_intrinsic_method(
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
    receiver_ty: TypeId,
    method: Symbol,
    arg_count: usize,
) -> bool {
    let resolved = types.peel_access_marker(receiver_ty).1;
    let raw = interner.resolve(method);
    let spelling = raw.strip_prefix("__faber_glyph_round:").unwrap_or(raw);
    if matches!(
        spelling,
        "__faber_glyph_transpose" | "__faber_glyph_imaginary"
    ) {
        return true;
    }
    radix_intrinsics::receivers_for_type_id(resolved, types)
        .iter()
        .any(|family| {
            radix_intrinsics::lookup_method(*family, spelling, arg_count).is_some()
                || locale_pack
                    .and_then(|pack| pack.intrinsic_canonical(*family, spelling))
                    .is_some_and(|canonical| {
                        radix_intrinsics::lookup_method(*family, canonical, arg_count).is_some()
                    })
        })
}

/// Names a statement run mentions and writes, and whether it continues the
/// enclosing loop. Nested loops and closures own their `continue`s.
struct Effects<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    locale_pack: Option<&'a LocalePack>,
    methods: &'a MethodIndex,
    mentioned: FxHashSet<DefId>,
    written: FxHashSet<DefId>,
    continues: bool,
    nested_loops: u32,
}

impl<'a> Effects<'a> {
    fn new(
        resolver: &'a Resolver,
        types: &'a TypeTable,
        interner: &'a Interner,
        locale_pack: Option<&'a LocalePack>,
        methods: &'a MethodIndex,
    ) -> Self {
        Self {
            resolver,
            types,
            interner,
            locale_pack,
            methods,
            mentioned: FxHashSet::default(),
            written: FxHashSet::default(),
            continues: false,
            nested_loops: 0,
        }
    }

    fn write(&mut self, place: &HirExpression) {
        if let Some(root) = place_root(place) {
            self.written.insert(root);
        }
    }

    /// `mut` markers and `mut` parameter positions write their argument place.
    fn write_mut_args(&mut self, callee_ty: Option<TypeId>, args: &[HirCallArg]) {
        let mut_params: Vec<bool> = match callee_ty.map(|ty| self.types.get(ty)) {
            Some(Type::Func(sig)) => sig
                .params
                .iter()
                .map(|param| param.mode == SemanticParamMode::MutRef)
                .collect(),
            _ => Vec::new(),
        };
        for (position, arg) in args.iter().enumerate() {
            let mut_param = mut_params.get(position).copied().unwrap_or(false);
            if mut_param || arg.marker == Some(HirArgMarker::Mut) {
                self.write(&arg.expr);
            }
        }
    }

    fn write_method_args(&mut self, receiver: &HirExpression, method: Symbol, args: &[HirCallArg]) {
        match self.methods.resolve_call(
            self.resolver,
            self.types,
            self.interner,
            self.locale_pack,
            receiver,
            method,
            args.len(),
        ) {
            MethodCallParams::Resolved(mut_params) => {
                for (position, arg) in args.iter().enumerate() {
                    let mut_param = mut_params.get(position).copied().unwrap_or(false);
                    if mut_param || arg.marker == Some(HirArgMarker::Mut) {
                        self.write(&arg.expr);
                    }
                }
            }
            MethodCallParams::KnownIntrinsic => {
                for arg in args {
                    if arg.marker == Some(HirArgMarker::Mut) {
                        self.write(&arg.expr);
                    }
                }
            }
            MethodCallParams::Unknown => {
                for arg in args {
                    self.write(&arg.expr);
                }
            }
        }
    }
}

impl HirVisitor for Effects<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::IncDec(inc_dec) => self.write(&inc_dec.target),
            HirStatementKind::Continue(_) if self.nested_loops == 0 => self.continues = true,
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.mentioned.insert(*def_id);
            }
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::Ref(_, target) => self.write(target),
            HirExpressionKind::ShapedConversionAssign(assign) => self.write(&assign.target),
            HirExpressionKind::Call(callee, _, args, _) => self.write_mut_args(callee.ty, args),
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.write_method_args(receiver, *method, args);
            }
            _ => {}
        }
        let owns_continue = matches!(
            expr.kind,
            HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForFields { .. }
                | HirExpressionKind::ForRange { .. }
                | HirExpressionKind::Closure(..)
        );
        self.nested_loops += u32::from(owns_continue);
        walk_expr(self, expr);
        self.nested_loops -= u32::from(owns_continue);
    }
}

/// Strip the carriers typecheck inserts around operands: lossless widening and
/// the implicit store conversion where an integer value lands in a slot.
fn peel_implicit(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::Widen { operand, .. } => peel_implicit(operand),
        HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            ..
        } => peel_implicit(source),
        _ => expr,
    }
}

fn place_root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Deref(base)
        | HirExpressionKind::Index(base, _)
        | HirExpressionKind::OptionalChain(base, _)
        | HirExpressionKind::NonNull(base, _) => place_root(base),
        _ => None,
    }
}
