//! CLI selection and failure policy for `faber explain` reference lookups.
//!
//! `faber_cli::explain` owns the locale-projected language registry, searching, and rendering;
//! `faber_cli::diagnostic_explain` owns diagnostic-code/issue lookup in embedded message packs.
//! This module selects a route and prints its output without compiling source or changing files.
//! Language terms use `locale` (current-package locale, then `en`, when absent); diagnostic queries
//! instead use `diagnostics_locale` (default `en`) without consulting the package reader locale.
//!
//! Clap enforces exclusive list/category/search/term modes before dispatch. List and term routes
//! support JSON; category and search routes are text-only. Missing terms/categories are usage
//! failures, an empty search exits 1, and load/serialization errors exit with `SOFTWARE` after
//! stderr diagnostics. Successful output goes to stdout; package locale discovery may read a
//! manifest, but reference content comes from the embedded corpus.

use crate::cli::ExplainArgs;
use faber_cli::diagnostic_explain;
use faber_cli::explain::{self, Registry};

/// Render the requested registry view or diagnostic explanation under CLI mode constraints.
///
/// Callers should provide clap-validated arguments. If constructed with conflicting modes, priority
/// is list, category, search, then term; `json` is ignored by the category and search branches.
/// Diagnostic-shaped terms are routed before language lookup and never fall back to it on a miss:
/// shape recognition does not establish that a diagnostic code/issue exists. Language aliases and
/// legacy spellings are resolved by the registry, not normalized in this adapter.
/// Prints successful results; errors print hints/diagnostics and terminate rather than returning
/// a `Result`. An absent term after the other branches prints usage and exits with `USAGE`.
pub(super) fn cmd_explain(args: ExplainArgs) {
    if args.list {
        let registry = load_registry(args.locale.as_deref());
        if args.json {
            match explain::render_list_json(&registry) {
                Ok(json) => println!("{json}"),
                Err(err) => {
                    eprintln!("error: {err}");
                    faber_cli::exit_status::exit_software();
                }
            }
        } else {
            print!("{}", explain::render_list(&registry));
        }
        return;
    }

    if args.codes {
        match diagnostic_explain::list_embedded_diagnostics(args.diagnostics_locale.as_deref()) {
            Ok(list) if args.json => match diagnostic_explain::render_code_list_json(&list) {
                Ok(json) => println!("{json}"),
                Err(err) => {
                    eprintln!("error: {err}");
                    faber_cli::exit_status::exit_software();
                }
            },
            Ok(list) => print!("{}", diagnostic_explain::render_code_list_plain(&list)),
            Err(err) => {
                eprintln!("error: failed to load diagnostic explanations: {err}");
                faber_cli::exit_status::exit_software();
            }
        }
        return;
    }

    if let Some(category) = args.category {
        let registry = load_registry(args.locale.as_deref());
        if let Some(output) = explain::render_category(&registry, &category) {
            print!("{output}");
        } else {
            eprintln!("error: no explanations found in category '{category}'");
            let categories = registry
                .categories()
                .into_iter()
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!("hint: available categories: {categories}");
            faber_cli::exit_status::exit_usage();
        }
        return;
    }

    if let Some(query) = args.search {
        let registry = load_registry(args.locale.as_deref());
        let hits = registry.search(&query);
        if hits.is_empty() {
            eprintln!("error: no matches found for '{query}'");
            eprintln!("hint: run `faber explain --list`");
            std::process::exit(1);
        }

        print!("{}", explain::render_search(&query, &hits));
        return;
    }

    let Some(term) = args.term else {
        eprintln!("error: no explain query was provided");
        eprintln!();
        eprintln!("Usage:");
        eprintln!("    faber explain <term>");
        eprintln!("    faber explain --locale <locale> <term>");
        eprintln!("    faber explain --list");
        eprintln!("    faber explain --codes");
        eprintln!("    faber explain --category <category>");
        eprintln!("    faber explain --search <query>");
        eprintln!();
        eprintln!("Examples:");
        eprintln!("    faber explain fn");
        eprintln!("    faber explain ≡");
        eprintln!("    faber explain ==");
        eprintln!("    faber explain --list");
        faber_cli::exit_status::exit_usage();
    };

    // A code/issue query belongs to the diagnostic catalog, not the reader-spelling registry.
    // Loading only that catalog also keeps its message locale independent of `--locale`.
    if diagnostic_explain::is_diagnostic_query(&term) {
        match diagnostic_explain::lookup_embedded_diagnostic(
            &term,
            args.diagnostics_locale.as_deref(),
        ) {
            Ok(Some(explanation)) if args.json => {
                match diagnostic_explain::render_json(&explanation) {
                    Ok(json) => {
                        println!("{json}");
                        return;
                    }
                    Err(err) => {
                        eprintln!("error: {err}");
                        faber_cli::exit_status::exit_software();
                    }
                }
            }
            Ok(Some(explanation)) => {
                print!("{}", diagnostic_explain::render_plain(&explanation));
                return;
            }
            Ok(None) => {
                eprintln!("error: no diagnostic explanation found for '{term}'");
                eprintln!("hint: check the diagnostic code and issue spelling");
                faber_cli::exit_status::exit_usage();
            }
            Err(err) => {
                eprintln!("error: failed to load diagnostic explanations: {err}");
                faber_cli::exit_status::exit_software();
            }
        }
    }

    let registry = load_registry(args.locale.as_deref());
    // An identity is only a hint after a miss: silently retrying it would bypass the selected
    // reader's authored spelling and make locale-specific lookup inconsistent with --list.
    let Some(lookup) = registry.lookup(&term) else {
        eprintln!("error: no explanation found for '{term}'");
        if let Some(spelling) = registry.spelling_of_identity(&term) {
            eprintln!("hint: in this reader locale '{term}' is spelled '{spelling}'");
        }
        eprintln!("hint: run `faber explain --list`");
        faber_cli::exit_status::exit_usage();
    };

    if args.json {
        match explain::render_json(&lookup) {
            Ok(json) => println!("{json}"),
            Err(err) => {
                eprintln!("error: {err}");
                faber_cli::exit_status::exit_software();
            }
        }
    } else {
        print!("{}", explain::render_plain(&lookup));
    }
}

/// Resolve the reader locale and build its embedded registry, or terminate with a software error.
///
/// `None` probes the current package's manifest, falling back to `en` if locale discovery yields
/// nothing; an explicit ID is trimmed by the loader. Unknown/empty explicit IDs and registry
/// validation failures are errors, not a request to silently substitute a different locale.
fn load_registry(locale: Option<&str>) -> Registry {
    match Registry::load_for_locale(locale) {
        Ok(registry) => registry,
        Err(err) => {
            eprintln!("error: failed to load the embedded reference: {err}");
            faber_cli::exit_status::exit_software();
        }
    }
}
