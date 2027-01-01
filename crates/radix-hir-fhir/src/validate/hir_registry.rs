use super::*;

/// Gather sparse node membership for the module and additional serialized blocks.
///
/// Items, nested statements, and expressions all contribute IDs. Blocks and
/// patterns do not add independent IDs. Defaults, annotations, retained
/// authored constant bodies, and extra sidecar blocks are included. Repeated
/// IDs collapse in the set rather than causing an error.
pub(crate) fn collect_hir_registry_for_hir<'a>(
    hir: &radix_hir::HirModule,
    additional_blocks: impl IntoIterator<Item = &'a radix_hir::HirBlock>,
    authored_types: &[radix_hir::HirAuthoredTypeUse],
) -> FxHashSet<radix_hir::HirId> {
    use radix_hir::{HirExpressionKind, HirStatementKind};

    /// Include statement IDs as well as expressions, since side tables can name either.
    fn collect_stmt(stmt: &radix_hir::HirStatement, registry: &mut FxHashSet<radix_hir::HirId>) {
        registry.insert(stmt.id);
        match &stmt.kind {
            HirStatementKind::Expr(expr)
            | HirStatementKind::Return(Some(expr))
            | HirStatementKind::ReturnThread(Some(expr))
            | HirStatementKind::ReduceNext(expr) => {
                collect_expr(expr, registry);
            }
            HirStatementKind::IncDec(inc) => collect_expr(&inc.target, registry),
            HirStatementKind::Local(local) => {
                if let Some(ref init) = local.init {
                    collect_expr(init, registry);
                }
            }
            HirStatementKind::Guard(cust) => {
                for clause in &cust.clauses {
                    collect_expr(&clause.cond, registry);
                    collect_block(&clause.body, registry);
                }
            }
            HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::Pass
            | HirStatementKind::Return(None)
            | HirStatementKind::ReturnThread(None)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop => {}
        }
    }

    fn collect_block(block: &radix_hir::HirBlock, registry: &mut FxHashSet<radix_hir::HirId>) {
        for stmt in &block.statements {
            collect_stmt(stmt, registry);
        }
        if let Some(ref expr) = block.expr {
            collect_expr(expr, registry);
        }
    }

    /// Follow semantic expression children, including defaults and conversion entries.
    fn collect_expr(expr: &radix_hir::HirExpression, registry: &mut FxHashSet<radix_hir::HirId>) {
        registry.insert(expr.id);
        match &expr.kind {
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                filter,
                body,
                identity,
                prelude,
                ..
            } => {
                collect_expr(source, registry);
                for extra in lockstep {
                    collect_expr(&extra.source, registry);
                }
                for stmt in prelude {
                    collect_stmt(stmt, registry);
                }
                if let Some(group) = group {
                    collect_expr(group, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                if let Some(body) = body {
                    collect_block(body, registry);
                }
                if let Some(identity) = identity {
                    collect_expr(identity, registry);
                }
            }
            HirExpressionKind::CarriedReduction { init, walk, .. } => {
                collect_expr(init, registry);
                collect_expr(walk, registry);
            }
            HirExpressionKind::CarriedReduce { init, nest, .. } => {
                collect_expr(init, registry);
                collect_expr(nest, registry);
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                collect_expr(source, registry);
                if let Some(group) = group {
                    collect_expr(group, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::Sort { source, body, .. } => {
                collect_expr(source, registry);
                if let Some(body) = body {
                    collect_block(body, registry);
                }
            }
            HirExpressionKind::SortKeys { source, range, .. } => {
                collect_expr(source, registry);
                if let Some(range) = range {
                    collect_expr(&range.expr, registry);
                }
            }
            HirExpressionKind::ShapedCompare(compare) => {
                collect_expr(compare.operands.left(), registry);
                collect_expr(compare.operands.right(), registry);
            }
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
                collect_expr(lhs, registry);
                collect_expr(rhs, registry);
            }
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Comptime(inner)
            | HirExpressionKind::Format { value: inner, .. } => {
                collect_expr(inner, registry);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                collect_expr(callee, registry);
                for arg in args {
                    collect_expr(&arg.expr, registry);
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                collect_expr(target, registry);
                collect_expr(value, registry);
            }
            HirExpressionKind::SinkInto { sink, item } => {
                collect_expr(sink, registry);
                collect_expr(item, registry);
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                collect_expr(call, registry);
                for selector in selected_arguments {
                    collect_expr(selector, registry);
                }
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                collect_expr(receiver, registry);
                for arg in args {
                    collect_expr(&arg.expr, registry);
                }
            }
            HirExpressionKind::Field(target, _) => {
                collect_expr(target, registry);
            }
            HirExpressionKind::Index(target, index) => {
                collect_expr(target, registry);
                collect_expr(index, registry);
            }
            HirExpressionKind::OptionalChain(base, chain) => {
                collect_expr(base, registry);
                match chain {
                    radix_hir::HirOptionalChainKind::Call(args) => {
                        for arg in args {
                            collect_expr(&arg.expr, registry);
                        }
                    }
                    radix_hir::HirOptionalChainKind::Index(e) => collect_expr(e, registry),
                    radix_hir::HirOptionalChainKind::Member(_) => {}
                }
            }
            HirExpressionKind::Marked { expr, .. }
            | HirExpressionKind::TypeCheck { expr, .. }
            | HirExpressionKind::Panic(expr)
            | HirExpressionKind::Throw(expr)
            | HirExpressionKind::LegacySuspend(expr)
            | HirExpressionKind::ReturnAwait(expr)
            | HirExpressionKind::Await(expr)
            | HirExpressionKind::Yield(expr) => {
                collect_expr(expr, registry);
            }
            HirExpressionKind::NonNull(base, chain) => {
                collect_expr(base, registry);
                match chain {
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            collect_expr(&arg.expr, registry);
                        }
                    }
                    radix_hir::HirNonNullKind::Index(e) => collect_expr(e, registry),
                    radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                }
            }
            HirExpressionKind::Block(block) => collect_block(block, registry),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                collect_expr(cond, registry);
                collect_block(then_block, registry);
                if let Some(cape) = then_catch {
                    collect_block(&cape.body, registry);
                }
                if let Some(else_block) = else_block {
                    collect_block(else_block, registry);
                }
            }
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => {
                for s in scrutinees {
                    collect_expr(s, registry);
                }
                for arm in arms {
                    collect_expr(&arm.body, registry);
                }
            }
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                for arm in arms {
                    collect_expr(&arm.body, registry);
                }
            }
            HirExpressionKind::PolicyTest { .. } => {}
            HirExpressionKind::For {
                iter: iterable,
                guard,
                filter,
                body,
                ..
            } => {
                collect_expr(iterable, registry);
                if let Some(guard) = guard {
                    collect_expr(&guard.cond, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    collect_expr(source, registry);
                }
                if let Some(guard) = guard {
                    collect_expr(&guard.cond, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::ForFields {
                source,
                guard,
                filter,
                authored_body,
                steps,
                ..
            } => {
                collect_expr(source, registry);
                if let Some(guard) = guard {
                    collect_expr(&guard.cond, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                collect_block(authored_body, registry);
                for step in steps {
                    collect_block(&step.body, registry);
                }
            }
            HirExpressionKind::MapFields {
                source,
                additional,
                authored_body,
                steps,
                ..
            } => {
                collect_expr(source, registry);
                for (source, _, _) in additional {
                    collect_expr(source, registry);
                }
                collect_block(authored_body, registry);
                for step in steps {
                    collect_block(&step.body, registry);
                }
            }
            // Range expressions can own side-table sites independently of the body.
            HirExpressionKind::ForRange { ranges, body, .. } => {
                for range in ranges {
                    collect_expr(range, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            }
            | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                target,
                source,
                recovery,
                ..
            }) => {
                collect_expr(target, registry);
                collect_expr(source, registry);
                if let Some(recovery) = recovery {
                    collect_expr(recovery, registry);
                }
            }
            HirExpressionKind::Array(elements) => {
                for elem in elements {
                    match elem {
                        radix_hir::HirArrayElement::Expr(e)
                        | radix_hir::HirArrayElement::Spread(e) => {
                            collect_expr(e, registry);
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, e) in fields {
                    collect_expr(e, registry);
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for e in elements {
                    collect_expr(e, registry);
                }
            }
            HirExpressionKind::FormatCall(_, args) => {
                for a in args {
                    collect_expr(a, registry);
                }
            }
            HirExpressionKind::Assert(expr, msg) => {
                collect_expr(expr, registry);
                if let Some(m) = msg {
                    collect_expr(m, registry);
                }
            }
            HirExpressionKind::Handled { body, catch } => {
                collect_block(body, registry);
                collect_block(&catch.body, registry);
            }
            HirExpressionKind::Trap(body) => {
                collect_block(body, registry);
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                collect_block(body, registry);
                collect_expr(default, registry);
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                for param in params {
                    if let Some(ref init) = param.default {
                        collect_expr(init, registry);
                    }
                }
                collect_expr(body, registry);
            }
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => {
                collect_expr(source, registry);
                if let Some(entries) = entries {
                    for entry in entries {
                        if let radix_hir::HirObjectKey::Computed(ref e)
                        | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                        {
                            collect_expr(e, registry);
                        }
                        if let Some(ref v) = entry.value {
                            collect_expr(v, registry);
                        }
                    }
                }
            }
            HirExpressionKind::PointConstruct { space, fields, .. } => {
                collect_space_expr_ids(space, registry);
                for entry in fields {
                    if let radix_hir::HirObjectKey::Computed(ref e)
                    | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                    {
                        collect_expr(e, registry);
                    }
                    if let Some(ref v) = entry.value {
                        collect_expr(v, registry);
                    }
                }
            }
            HirExpressionKind::SpaceSpecialize { space } => {
                collect_space_expr_ids(space, registry);
            }
            HirExpressionKind::Conversion {
                source, recovery, ..
            }
            | HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
                source,
                recovery,
                ..
            }) => {
                collect_expr(source, registry);
                if let Some(r) = recovery {
                    collect_expr(r, registry);
                }
            }
            HirExpressionKind::Widen { operand, .. } => collect_expr(operand, registry),
            HirExpressionKind::Route { opener, .. } => {
                if let Some(o) = opener {
                    collect_expr(o, registry);
                }
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                collect_expr(start, registry);
                collect_expr(end, registry);
                if let Some(s) = step {
                    collect_expr(s, registry);
                }
            }
            HirExpressionKind::Path(_)
            | HirExpressionKind::Literal(_)
            | HirExpressionKind::Embed(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::ReadLine
            | HirExpressionKind::Error => {}
        }
    }

    /// Annotation payloads can own HIR sites even when no executable body uses them.
    fn collect_annotation(
        ann: &radix_hir::HirAnnotation,
        registry: &mut FxHashSet<radix_hir::HirId>,
    ) {
        for field in &ann.fields {
            if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
                collect_expr(e, registry);
            }
        }
    }

    fn collect_space_expr_ids(
        space: &radix_hir::HirSpaceExpr,
        registry: &mut FxHashSet<radix_hir::HirId>,
    ) {
        registry.insert(space.id);
        match &space.kind {
            radix_hir::HirSpaceExprKind::Named { .. } => {}
            radix_hir::HirSpaceExprKind::Paren(inner)
            | radix_hir::HirSpaceExprKind::Specialize { base: inner, .. } => {
                collect_space_expr_ids(inner, registry);
            }
            radix_hir::HirSpaceExprKind::Apply { base, args } => {
                collect_space_expr_ids(base, registry);
                for arg in args {
                    collect_expr(arg, registry);
                }
            }
            radix_hir::HirSpaceExprKind::Binder { domain, body, .. } => {
                collect_space_expr_ids(domain, registry);
                collect_space_expr_ids(body, registry);
            }
            radix_hir::HirSpaceExprKind::Refine { base, constraints } => {
                collect_space_expr_ids(base, registry);
                for constraint in constraints {
                    for ann in &constraint.annotations {
                        collect_annotation(ann, registry);
                    }
                    collect_expr(&constraint.predicate, registry);
                }
            }
            radix_hir::HirSpaceExprKind::Mapping {
                domain: left,
                codomain: right,
            }
            | radix_hir::HirSpaceExprKind::Binary { left, right, .. }
            | radix_hir::HirSpaceExprKind::Relation { left, right } => {
                collect_space_expr_ids(left, registry);
                collect_space_expr_ids(right, registry);
            }
        }
    }

    let mut registry = FxHashSet::default();

    for item in &hir.items {
        registry.insert(item.id);
        for ann in &item.annotations {
            collect_annotation(ann, &mut registry);
        }
        match &item.kind {
            radix_hir::HirItemKind::Function(func) => {
                for param in &func.params {
                    if let Some(ref init) = param.default {
                        collect_expr(init, &mut registry);
                    }
                }
                if let Some(cli_args) = &func.cli_args
                    && let Some(default) = &cli_args.default
                {
                    collect_expr(default, &mut registry);
                }
                if let Some(ref body) = func.body {
                    collect_block(body, &mut registry);
                }
            }
            radix_hir::HirItemKind::Struct(s) => {
                for field in &s.fields {
                    for ann in &field.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    if let Some(ref init) = field.init {
                        collect_expr(init, &mut registry);
                    }
                }
                for method in &s.methods {
                    for ann in &method.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    for param in &method.func.params {
                        if let Some(ref init) = param.default {
                            collect_expr(init, &mut registry);
                        }
                    }
                    if let Some(cli_args) = &method.func.cli_args
                        && let Some(default) = &cli_args.default
                    {
                        collect_expr(default, &mut registry);
                    }
                    if let Some(ref body) = method.func.body {
                        collect_block(body, &mut registry);
                    }
                }
            }
            radix_hir::HirItemKind::Interface(iface) => {
                for size in &iface.sizes {
                    for ann in &size.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                }
                for method in &iface.methods {
                    for param in &method.params {
                        if let Some(ref init) = param.default {
                            collect_expr(init, &mut registry);
                        }
                    }
                }
            }
            radix_hir::HirItemKind::Constant(c) => {
                collect_expr(&c.value, &mut registry);
                // The authored `comptime { … }` body survives folding in
                // `statica.authored`; walk it so its HirIds stay resolvable.
                if let Some(statica) = &c.statica
                    && let Some(authored) = &statica.authored
                {
                    collect_expr(authored, &mut registry);
                }
            }
            radix_hir::HirItemKind::Space(space) => {
                for param in &space.value_params {
                    if let Some(init) = &param.default {
                        collect_expr(init, &mut registry);
                    }
                }
                if let Some(derived) = &space.derived {
                    collect_space_expr_ids(derived, &mut registry);
                }
                for axis in &space.axes {
                    for ann in &axis.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    collect_expr(&axis.domain, &mut registry);
                }
                for constraint in &space.constraints {
                    for ann in &constraint.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    collect_expr(&constraint.predicate, &mut registry);
                }
                for method in &space.methods {
                    for ann in &method.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    collect_expr(&method.body, &mut registry);
                }
            }
            _ => {}
        }
    }
    if let Some(ref entry) = hir.entry {
        collect_block(entry, &mut registry);
    }
    // Entry annotations can own side-table sites without an executable entry block.
    for ann in &hir.entry_annotations {
        collect_annotation(ann, &mut registry);
    }
    fn collect_type_form_space_ids(
        form: &radix_hir::HirTypeForm,
        registry: &mut FxHashSet<radix_hir::HirId>,
    ) {
        for arg in &form.args {
            match arg {
                radix_hir::HirTypeFormArg::Type(child) => {
                    collect_type_form_space_ids(child, registry);
                }
                radix_hir::HirTypeFormArg::Space(space) => {
                    collect_space_expr_ids(space, registry);
                }
                radix_hir::HirTypeFormArg::Size(_)
                | radix_hir::HirTypeFormArg::Name(_)
                | radix_hir::HirTypeFormArg::Range(_)
                | radix_hir::HirTypeFormArg::Policy(_) => {}
            }
        }
    }

    for block in additional_blocks {
        collect_block(block, &mut registry);
    }
    for authored in authored_types {
        collect_type_form_space_ids(&authored.form, &mut registry);
    }

    registry
}
