//! Checked space cardinality inspection without traversing the domain.

use radix::hir::HirItemKind;
use radix::module::driver::{AnalyzeRequest, AnalyzedModule, Session, analyze_source};
use radix_types::SpaceRef;
use radix_types::space_expr::{SpaceExprArena, SpaceMemberCount};
use radix_types::space_mapping::{NUMERIC_COUNT_BITS, member_count};

// Independent from numeric expansion: a large expression must not flood the terminal.
const EXPRESSION_BYTES: usize = 4096;

pub(super) fn cmd_inspect_spaces(args: &crate::cli::SpaceInspectArgs) {
    let input = vec![args.input.clone()];
    let (name, source) = super::read_source(&input);
    let (config, diagnostics_locale) =
        super::single_file_locale_config_and_pack(&input, None, None);
    let session = Session::new(config);
    let mut unit = match analyze_source(&session, &name, &source, AnalyzeRequest::default()) {
        Ok(unit) => unit,
        Err(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(
                &diagnostics,
                radix::services::DiagnosticMode::Diagnostics,
                diagnostics_locale.as_ref(),
            );
            faber_cli::exit_status::exit_for_diagnostics(&diagnostics);
        }
    };
    let stdout = std::io::stdout();
    let mut output = std::io::BufWriter::new(stdout.lock());
    if let Err(error) = inspect_spaces(&mut unit, args.numeric, &mut output)
        && error.kind() != std::io::ErrorKind::BrokenPipe
    {
        eprintln!("error: cannot write space inspection: {error}");
        faber_cli::exit_status::exit_cant_create();
    }
}

fn inspect_spaces(
    unit: &mut AnalyzedModule,
    numeric: bool,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    for item in &unit.hir.items {
        let HirItemKind::Space(space) = &item.kind else {
            continue;
        };
        let name = unit.interner.resolve(space.name);
        let mut arena = SpaceExprArena::default();
        let count = member_count(&SpaceRef::Named(item.def_id), &mut unit.types, &mut arena);
        let summary = match count {
            Ok(Some(SpaceMemberCount::Exact(expr))) => {
                let concrete = arena.is_concrete(expr);
                let expression = arena
                    .render(expr, EXPRESSION_BYTES)
                    .map(|text| name_size_symbols(&text, &unit.interner))
                    .unwrap_or_else(|_| "<expression exceeds display limit>".to_owned());
                if !concrete {
                    if numeric {
                        format!(
                            "symbolic {expression}; numeric unavailable (unresolved dependency)"
                        )
                    } else {
                        format!("symbolic {expression}")
                    }
                } else if numeric {
                    match arena.materialize(expr, NUMERIC_COUNT_BITS) {
                        Some(value) => format!("exact {value}"),
                        None => format!(
                            "exact {expression}; numeric unavailable (exceeds {NUMERIC_COUNT_BITS}-bit budget)"
                        ),
                    }
                } else {
                    format!("exact {expression}")
                }
            }
            Ok(Some(SpaceMemberCount::UnknownPredicate)) if numeric => {
                "deferred predicate; numeric unavailable (membership not counted)".to_owned()
            }
            Ok(Some(SpaceMemberCount::UnknownPredicate)) => "deferred predicate".to_owned(),
            Ok(None) => "unresolved domain or extent".to_owned(),
            Err(radix_types::space_mapping::MappingCountError::BudgetExceeded) => {
                "budget exceeded (exceeds count budget)".to_owned()
            }
            Err(error) => format!("unavailable ({error:?})"),
        };
        writeln!(out, "{name}: {summary}")?;
    }
    out.flush()
}

// Space expressions use arena-local size#<symbol-id> handles. Show the authored
// names from the matching analysis interner while keeping output bounded.
fn name_size_symbols(text: &str, interner: &radix::lexer::Interner) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(pos) = rest.find("size#") {
        out.push_str(&rest[..pos]);
        rest = &rest[pos + 5..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let Some(id) = rest[..digits].parse::<u32>().ok() else {
            out.push_str("size#");
            continue;
        };
        let name = interner.resolve(radix::lexer::Symbol(id));
        if name.len() > EXPRESSION_BYTES.saturating_sub(out.len().saturating_add(6)) {
            return "<expression exceeds display limit>".to_owned();
        }
        out.push_str("size(");
        out.push_str(name);
        out.push(')');
        rest = &rest[digits..];
        if out.len() > EXPRESSION_BYTES {
            return "<expression exceeds display limit>".to_owned();
        }
    }
    out.push_str(rest);
    if out.len() > EXPRESSION_BYTES {
        "<expression exceeds display limit>".to_owned()
    } else {
        out
    }
}

#[cfg(test)]
#[path = "space_inspect_test.rs"]
mod tests;
