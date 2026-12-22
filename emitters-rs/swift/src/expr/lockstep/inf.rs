//! Lockstep walks involving unbounded integer entries.
use super::*;

fn element_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<TypeId> {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Range(elem, _) => return Some(*elem),
            _ => return None,
        }
    }
}

pub(super) fn needs_magnus(codegen: &SwiftCodegen<'_>, sources: &[HirExpression]) -> bool {
    sources.iter().any(|source| {
        source.ty.and_then(|ty| element_type(codegen, ty)).is_some_and(|ty| super::super::inf::is_inf_type(codegen, ty)) ||
        matches!(&source.kind, HirExpressionKind::Range { start, end, step, .. } if [Some(&**start), Some(&**end), step.as_deref()].into_iter().flatten().any(|part| super::super::inf::is_inf_expr(codegen, part)))
    })
}

struct Axis {
    from: String,
    to: String,
    step: String,
    inclusive: String,
    implied: String,
    binder: Option<String>,
}

enum Entry {
    Range(Axis),
    List(String),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate(
    codegen: &SwiftCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Refuse unsupported sources before writing or marking helpers, even when
    // an earlier source selects the arbitrary-precision path.
    for source in sources {
        if source.ty.is_some_and(|mut ty| {
            loop {
                match codegen.ty(ty) {
                    Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                    Type::Tensor(..) => break true,
                    _ => break false,
                }
            }
        }) {
            return Err(CodegenError::not_yet(
                "Swift lockstep walk cannot walk tensor sources".to_owned(),
                vec![DiagnosticArg::new("issue", "swift_lockstep_tensor_source")],
            ));
        }
        if !matches!(source.kind, HirExpressionKind::Range { .. })
            && source
                .ty
                .and_then(|ty| element_type(codegen, ty))
                .is_some_and(|ty| super::super::inf::is_inf_type(codegen, ty))
        {
            return Err(super::super::inf::unsupported("a stored lockstep range"));
        }
    }
    let seed = bindings[0].0.0;
    codegen.uses_magnus.set(true);
    codegen.uses_trap_helpers.set(true);
    writer.writeln("do {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = (|| {
            let mut entries = Vec::new();
            for (i, source) in sources.iter().enumerate() {
                let prefix = format!("_fabinfzip{seed}_{i}");
                let binder = source.ty.and_then(|ty| element_type(codegen, ty)).and_then(|ty| crate::types::type_to_swift(codegen, ty).ok());
                if let HirExpressionKind::Range { start, end, step, kind, implied_start, .. } = &source.kind {
                    for (suffix, expr) in [("from", Some(&**start)), ("to", Some(&**end)), ("step", step.as_deref())] {
                        writer.write(&format!("let {prefix}_{suffix} = "));
                        if let Some(expr) = expr { super::super::inf::write_inf_destination(codegen, expr, writer)?; }
                        else { writer.write("Magnus.one()"); }
                        writer.newline();
                    }
                    writer.writeln(&format!("if {prefix}_step <= Magnus.zero() {{ faberFail(\"range step must be positive\", 70) }}"));
                    entries.push(Entry::Range(Axis { from: format!("{prefix}_from"), to: format!("{prefix}_to"), step: format!("{prefix}_step"), inclusive: (*kind == HirRangeKind::Inclusive).to_string(), implied: implied_start.to_string(), binder }));
                } else if source.ty.is_some_and(|ty| is_intervallum_type(codegen, ty)) {
                    // Stored intervals of unbounded elements are not representable.
                    if binder.as_deref() == Some("Magnus") {
                        return Err(super::super::inf::unsupported("a stored lockstep range"));
                    }
                    writer.write(&format!("let {prefix}_stored = "));
                    generate_expr(codegen, source, writer)?;
                    writer.newline();
                    writer.writeln(&format!("if {prefix}_stored.3 <= 0 {{ faberFail(\"range step must be positive\", 70) }}"));
                    let unsigned = binder.as_deref().is_some_and(|name| name.starts_with("UInt"));
                    let carrier = if unsigned { "UInt64" } else { "Int64" };
                    entries.push(Entry::Range(Axis { from: format!("Magnus({carrier}({prefix}_stored.0))"), to: format!("Magnus({carrier}({prefix}_stored.1))"), step: format!("Magnus({carrier}({prefix}_stored.3))"), inclusive: format!("{prefix}_stored.2"), implied: format!("{prefix}_stored.4"), binder }));
                } else {
                    writer.write(&format!("let {prefix}_list = "));
                    generate_expr(codegen, source, writer)?;
                    writer.newline();
                    entries.push(Entry::List(format!("{prefix}_list")));
                }
            }
            // Compare arbitrary precision counts before any body executes.
            for (i, entry) in entries.iter().enumerate() {
                let count = format!("_fabinfzip{seed}_count{i}");
                match entry {
                    Entry::List(list) => writer.writeln(&format!("let {count} = Magnus(UInt64({list}.count))")),
                    Entry::Range(a) => {
                        let from = &a.from; let to = &a.to; let step = &a.step;
                        let up = format!("({} || {from} <= {to})", a.implied);
                        let distance = format!("({up} ? ({to} - {from}) : ({from} - {to}))");
                        let empty = format!("({up} ? ({} ? {from} > {to} : {from} >= {to}) : (!{} && {from} == {to}))", a.inclusive, a.inclusive);
                        writer.writeln(&format!("let {count} = {empty} ? Magnus.zero() : faberMDiv({distance} - ({} ? Magnus.zero() : Magnus.one()), {step}) + Magnus.one()", a.inclusive));
                    }
                }
                if i > 0 { writer.writeln(&format!("if {count} != _fabinfzip{seed}_count0 {{ faberFail(\"iteration sources must have equal length\", 70) }}")); }
            }
            for (i, entry) in entries.iter().enumerate() {
                if let Entry::Range(a) = entry {
                    writer.writeln(&format!("var _fabinfzip{seed}_cursor{i} = {}", a.from));
                    writer.writeln(&format!("let _fabinfzip{seed}_advance{i} = ({} || {} <= {}) ? {} : -{}", a.implied, a.from, a.to, a.step, a.step));
                }
            }
            writer.writeln(&format!("var _fabinfzip{seed}_index = 0"));
            writer.writeln(&format!("var _fabinfzip{seed}_remaining = _fabinfzip{seed}_count0"));
            writer.writeln(&format!("while _fabinfzip{seed}_remaining > Magnus.zero() {{"));
            let mut body = Ok(());
            writer.indented(|writer| {
                writer.writeln("defer {");
                writer.indented(|writer| {
                    writer.writeln(&format!("_fabinfzip{seed}_remaining = _fabinfzip{seed}_remaining - Magnus.one()"));
                    writer.writeln(&format!("_fabinfzip{seed}_index &+= 1"));
                    for (i, entry) in entries.iter().enumerate() {
                        if matches!(entry, Entry::Range(_)) { writer.writeln(&format!("_fabinfzip{seed}_cursor{i} = _fabinfzip{seed}_cursor{i} + _fabinfzip{seed}_advance{i}")); }
                    }
                });
                writer.writeln("}");
                if let Some((id, _)) = coordinates.first() { writer.writeln(&format!("{} {} = _fabinfzip{seed}_index", if mutable { "var" } else { "let" }, codegen.resolve_def(*id))); }
                for (i, ((id, _), entry)) in bindings.iter().zip(&entries).enumerate() {
                    let value = match entry {
                        Entry::List(list) => format!("{list}[_fabinfzip{seed}_index]"),
                        Entry::Range(a) => match a.binder.as_deref() {
                            None | Some("Magnus") => format!("_fabinfzip{seed}_cursor{i}"),
                            Some(ty) => { let accessor = if ty.starts_with("UInt") { "toUInt64" } else { "toInt64" }; format!("{ty}(_fabinfzip{seed}_cursor{i}.{accessor}()!)") }
                        }
                    };
                    writer.writeln(&format!("{} {} = {value}", if mutable { "var" } else { "let" }, codegen.resolve_def(*id)));
                }
                body = generate_block_stmts(codegen, block, writer);
            });
            body?;
            writer.writeln("}");
            Ok(())
        })();
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// Hold and compare arbitrary-precision reduction axes before making iterators.
pub(super) fn generate_reduction_ranges(
    codegen: &SwiftCodegen<'_>,
    sources: &[HirExpression],
    seed: u32,
    range_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_magnus.set(true);
    codegen.uses_trap_helpers.set(true);
    let mut axes = Vec::with_capacity(sources.len());
    for (index, source) in sources.iter().enumerate() {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            implied_start,
            ..
        } = &source.kind
        else {
            return Err(super::super::inf::unsupported(
                "a stored lockstep reduction range",
            ));
        };
        let prefix = format!("_fabinfzip{seed}_{index}");
        for (suffix, expression) in [
            ("from", Some(&**start)),
            ("to", Some(&**end)),
            ("step", step.as_deref()),
        ] {
            writer.write(&format!("let {prefix}_{suffix} = "));
            if let Some(expression) = expression {
                super::super::inf::write_inf_destination(codegen, expression, writer)?;
            } else {
                writer.write("Magnus.one()");
            }
            writer.newline();
        }
        writer.writeln(&format!(
            "if {prefix}_step <= Magnus.zero() {{ faberFail(\"range step must be positive\", 70) }}"
        ));
        let binder = source
            .ty
            .and_then(|ty| element_type(codegen, ty))
            .and_then(|ty| crate::types::type_to_swift(codegen, ty).ok());
        axes.push(Axis {
            from: format!("{prefix}_from"),
            to: format!("{prefix}_to"),
            step: format!("{prefix}_step"),
            inclusive: (*kind == HirRangeKind::Inclusive).to_string(),
            implied: implied_start.to_string(),
            binder,
        });
    }
    for (index, axis) in axes.iter().enumerate() {
        let (from, to, step) = (&axis.from, &axis.to, &axis.step);
        let up = format!("({} || {from} <= {to})", axis.implied);
        let distance = format!("({up} ? ({to} - {from}) : ({from} - {to}))");
        let empty = format!(
            "({up} ? ({} ? {from} > {to} : {from} >= {to}) : (!{} && {from} == {to}))",
            axis.inclusive, axis.inclusive
        );
        writer.writeln(&format!("let _fabinfzip{seed}_count{index} = {empty} ? Magnus.zero() : faberMDiv({distance} - ({} ? Magnus.zero() : Magnus.one()), {step}) + Magnus.one()", axis.inclusive));
        if index > 0 {
            writer.writeln(&format!("if _fabinfzip{seed}_count{index} != _fabinfzip{seed}_count0 {{ faberFail(\"iteration sources must have equal length\", 70) }}"));
        }
    }
    for (index, axis) in axes.iter().enumerate() {
        let name = if index == 0 {
            range_name.to_owned()
        } else {
            format!("_fabreduce_join{seed}_{}", index - 1)
        };
        let ty = axis.binder.as_deref().unwrap_or("Magnus");
        let value = if ty == "Magnus" {
            "state.cursor".to_owned()
        } else {
            let accessor = if ty.starts_with("UInt") {
                "toUInt64"
            } else {
                "toInt64"
            };
            format!("{ty}(state.cursor.{accessor}()!)")
        };
        writer.write(if index == 0 { "let " } else { "var " });
        writer.write(&format!("{name} = sequence(state: (cursor: {}, remaining: _fabinfzip{seed}_count{index}), next: {{ (state: inout (cursor: Magnus, remaining: Magnus)) -> {ty}? in if state.remaining <= Magnus.zero() {{ return nil }}; let value = {value}; state.remaining = state.remaining - Magnus.one(); state.cursor = state.cursor + (({} || {} <= {}) ? {} : -{}); return value }})", axis.from, axis.implied, axis.from, axis.to, axis.step, axis.step));
        if index != 0 {
            writer.write(".makeIterator()");
        }
        writer.newline();
    }
    Ok(())
}
