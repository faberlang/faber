//! Embedded corpus inspection and emission handlers (`list`, `search`, `show`, `emit`).

use faber_cli_core::cli::{
    CorpusEmitArgs, CorpusFilterArgs, CorpusListArgs, CorpusSearchArgs, CorpusShowArgs,
};
use faber_cli_core::corpus_index::CorpusEntryMeta;
use faber_cli_core::embedded_corpus::{self, CorpusFilter, LocaleProjection};
use faber_cli_core::exit_status;
use serde_json::json;

fn to_filter(args: &CorpusFilterArgs) -> CorpusFilter {
    CorpusFilter {
        suite: args.suite.clone(),
        term: args.term.clone(),
        kind: args.kind.clone(),
        category: args.category.clone(),
        grammar: args.grammar.clone(),
        related: args.related.clone(),
        diagnostic: args.diagnostic.clone(),
        include_reject: args.reject,
    }
}

fn resolve_reader_locale(explicit: Option<&str>) -> String {
    embedded_corpus::resolve_active_locale(explicit)
}

fn display_term(entry: &CorpusEntryMeta, projection: Option<&LocaleProjection>) -> String {
    projection.map_or_else(|| entry.term.clone(), |proj| proj.term_for(entry))
}

fn display_summary(entry: &CorpusEntryMeta, projection: Option<&LocaleProjection>) -> String {
    projection.map_or_else(
        || entry.summary.clone(),
        |proj| proj.summary_for(&entry.summary),
    )
}

fn entry_to_json(
    entry: &CorpusEntryMeta,
    projection: Option<&LocaleProjection>,
) -> serde_json::Value {
    json!({
        "id": entry.id,
        "suite": entry.suite,
        "term": entry.term,
        "display_term": display_term(entry, projection),
        "kind": entry.kind,
        "category": entry.category,
        "locale": entry.locale,
        "canonical": entry.canonical,
        "is_reject": entry.is_reject,
        "diagnostics": entry.diagnostics,
        "grammar": entry.grammar,
        "related": entry.related,
        "summary": display_summary(entry, projection),
        "is_package": entry.is_package,
    })
}

fn print_json(value: &serde_json::Value) {
    match serde_json::to_string_pretty(value) {
        Ok(text) => println!("{text}"),
        Err(err) => {
            eprintln!("error: serialize corpus JSON: {err}");
            exit_status::exit_software();
        }
    }
}

fn print_entries(
    entries: &[&CorpusEntryMeta],
    projection: Option<&LocaleProjection>,
    json_out: bool,
    empty_hint: Option<&str>,
) {
    if json_out {
        let rows: Vec<serde_json::Value> = entries
            .iter()
            .map(|e| entry_to_json(e, projection))
            .collect();
        print_json(&serde_json::Value::Array(rows));
        return;
    }
    if entries.is_empty() {
        if let Some(hint) = empty_hint {
            eprintln!("{hint}");
        }
        return;
    }
    for entry in entries {
        let mut tags = Vec::new();
        if entry.is_reject {
            if entry.diagnostics.is_empty() {
                tags.push("reject".to_owned());
            } else {
                tags.push(format!("reject:{}", entry.diagnostics.join(",")));
            }
        }
        if !entry.canonical {
            tags.push("non-canonical".to_owned());
        }
        let tag_str = if tags.is_empty() {
            String::new()
        } else {
            format!(" [{}]", tags.join(" "))
        };
        let term = display_term(entry, projection);
        let summary = display_summary(entry, projection);
        if summary.is_empty() {
            println!("{}  [{}]  {}{}", entry.id, entry.category, term, tag_str);
        } else {
            println!(
                "{}  [{}]  {}{} — {}",
                entry.id, entry.category, term, tag_str, summary
            );
        }
    }
}

pub(super) fn cmd_list(args: &CorpusListArgs) {
    let filter = to_filter(&args.filter);
    let locale = resolve_reader_locale(args.locale.as_deref());
    let projection = LocaleProjection::load(Some(&locale));
    let hits = embedded_corpus::search(None, &filter, Some(&locale)).unwrap_or_else(|err| {
        eprintln!("error: {err}");
        exit_status::exit_software();
    });
    print_entries(
        &hits,
        projection.as_ref(),
        args.filter.json,
        Some("no embedded corpus entries match the given filters"),
    );
}

pub(super) fn cmd_search(args: &CorpusSearchArgs) {
    let filter = to_filter(&args.filter);
    let locale = resolve_reader_locale(args.locale.as_deref());
    let projection = LocaleProjection::load(Some(&locale));
    let query = (!args.query.is_empty()).then(|| args.query.join(" "));
    let hits =
        embedded_corpus::search(query.as_deref(), &filter, Some(&locale)).unwrap_or_else(|err| {
            eprintln!("error: {err}");
            exit_status::exit_software();
        });
    if hits.is_empty() && !args.filter.json {
        eprintln!("error: no embedded corpus entries matched");
        eprintln!("hint: try `faber corpus list` or pass `--reject` for negative cases");
        std::process::exit(exit_status::FAILURE);
    }
    print_entries(&hits, projection.as_ref(), args.filter.json, None);
}

pub(super) fn cmd_show(args: &CorpusShowArgs) {
    let target_locale = resolve_reader_locale(args.locale.as_deref());
    let entry = embedded_corpus::resolve_entry_in_locale(&args.id, Some(&target_locale))
        .unwrap_or_else(|err| {
            eprintln!("error: {err}");
            exit_status::exit_usage();
        });
    let raw = embedded_corpus::read_source(entry).unwrap_or_else(|err| {
        eprintln!("error: {err}");
        exit_status::exit_software();
    });
    let rendered = render_entry_source(entry, raw, &target_locale, args.locale.is_some())
        .unwrap_or_else(|(status, err)| {
            eprintln!("error: {err}");
            std::process::exit(status);
        });
    let projection = LocaleProjection::load(Some(&rendered.rendered_locale));
    let term = display_term(entry, projection.as_ref());
    let summary = display_summary(entry, projection.as_ref());

    if args.json {
        let payload = json!({
            "id": entry.id,
            "suite": entry.suite,
            "term": entry.term,
            "display_term": term,
            "kind": entry.kind,
            "category": entry.category,
            "locale": entry.locale,
            "rendered_locale": rendered.rendered_locale,
            "canonical": entry.canonical,
            "is_reject": entry.is_reject,
            "diagnostics": entry.diagnostics,
            "grammar": entry.grammar,
            "related": entry.related,
            "summary": summary,
            "is_package": entry.is_package,
            "source": rendered.source,
            "raw": raw,
        });
        print_json(&payload);
        return;
    }

    println!("ID:       {}", entry.id);
    println!("Term:     {term} ({}, {})", entry.category, entry.kind);
    if let Some(note) = rendered.unconverted_note {
        println!(
            "Locale:   {} (authored: {}; {note})",
            rendered.rendered_locale, entry.locale
        );
    } else {
        println!(
            "Locale:   {} (authored: {})",
            rendered.rendered_locale, entry.locale
        );
    }
    if !entry.canonical {
        println!("Status:   non-canonical");
    }
    if entry.is_reject {
        if entry.diagnostics.is_empty() {
            println!("Expected: compile error (expected-failure case)");
        } else {
            println!(
                "Expected: diagnostic {} (expected-failure case)",
                entry.diagnostics.join(", ")
            );
        }
    }
    if !summary.is_empty() {
        println!("Summary:  {summary}");
    }
    println!();
    print!("{}", rendered.source);
    if !rendered.source.ends_with('\n') {
        println!();
    }
}

struct RenderedEntry {
    source: String,
    rendered_locale: String,
    unconverted_note: Option<&'static str>,
}

fn render_entry_source(
    entry: &CorpusEntryMeta,
    raw: &str,
    target_locale: &str,
    explicit_locale: bool,
) -> Result<RenderedEntry, (i32, String)> {
    if target_locale == entry.locale {
        return Ok(RenderedEntry {
            source: raw.to_owned(),
            rendered_locale: entry.locale.clone(),
            unconverted_note: None,
        });
    }
    if entry.is_reject {
        return Ok(RenderedEntry {
            source: raw.to_owned(),
            rendered_locale: entry.locale.clone(),
            unconverted_note: Some("unconverted: expected-failure case"),
        });
    }
    #[cfg(feature = "hir-faber")]
    {
        let _explicit = explicit_locale;
        // WHY: `reemit_faber` discovers imports (including `norma:*` and sibling
        // `./…` modules) only for an existing file path, and embedded corpus
        // entries must resolve `norma:*` from the binary's embedded library
        // rather than relying on the caller's working directory.
        let root = embedded_corpus::materialize_corpus_root()
            .map_err(|err| (exit_status::SOFTWARE, err))?;
        let doc_path = root.join(&entry.entry_file);
        faber_cli_core::library::reconfigure_library_home_for_input(&doc_path, true);
        let policy = radix::module::driver::DiagnosticPolicy::default();
        faber_cli_core::commands::format::convert_single_doc_with_pack(
            &doc_path,
            target_locale,
            Some(&entry.locale),
            raw,
            radix::services::DiagnosticMode::Normal,
            None,
            &policy,
            false,
        )
        .map(|source| RenderedEntry {
            source,
            rendered_locale: target_locale.to_owned(),
            unconverted_note: None,
        })
        .map_err(|_| {
            (
                exit_status::DATA_ERROR,
                format!(
                    "failed to convert '{}' from locale '{}' to '{target_locale}'",
                    entry.id, entry.locale
                ),
            )
        })
    }
    #[cfg(not(feature = "hir-faber"))]
    {
        if explicit_locale {
            return Err((
                exit_status::UNAVAILABLE,
                format!(
                    "cannot convert '{}' from locale '{}' to '{target_locale}': faber was built without feature `hir-faber`",
                    entry.id, entry.locale
                ),
            ));
        }
        Ok(RenderedEntry {
            source: raw.to_owned(),
            rendered_locale: entry.locale.clone(),
            unconverted_note: Some("unconverted: built without hir-faber"),
        })
    }
}

pub(super) fn cmd_emit(args: &CorpusEmitArgs) {
    let locale = resolve_reader_locale(args.locale.as_deref());
    let entry =
        embedded_corpus::resolve_entry_in_locale(&args.id, Some(&locale)).unwrap_or_else(|err| {
            eprintln!("error: {err}");
            exit_status::exit_usage();
        });
    let root = embedded_corpus::materialize_corpus_root().unwrap_or_else(|err| {
        eprintln!("error: {err}");
        exit_status::exit_software();
    });
    let input_path = if entry.is_package {
        root.join(&entry.id)
    } else {
        root.join(&entry.entry_file)
    };
    faber_cli_core::commands::emit_corpus_target(args.target, &input_path, args.locale.clone());
}

#[cfg(all(test, feature = "hir-faber"))]
#[path = "embedded_test.rs"]
mod tests;
