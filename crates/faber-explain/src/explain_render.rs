//! Plain-text presentation for language-reference lookup and search results.
//!
//! Receives borrowed `Lookup`/`SearchHit` values, normally from the validated `explain::Registry`,
//! and returns owned strings without printing, loading packs, or running source examples. Registry
//! construction and JSON/list/category output live in `explain`; this file only owns page/search
//! layout. It trusts supplied entries and does not revalidate redirects or reorder search hits.
//!
//! Exact and alias lookups use a normal reference page; legacy lookups show an explicit redirect,
//! and `<type>.<member>` lookups show the parent page plus a METHOD section.
//! Sections have fixed headings and indentation, no terminal styling, and deterministic separators.
//! Description extraction strips triple-backtick blocks; only the first `fab` block is shown as an
//! example. These are small textual heuristics, not Markdown parsing or Faber formatting. Missing
//! prose falls back to the summary, missing examples are omitted, and malformed snippet braces do
//! not become diagnostics. Unicode terminal-cell alignment and source validity are not established
//! by this renderer; source parsing and re-emission belong to compiler services. Entry text is
//! copied without escaping tabs, newlines, or terminal control characters: callers needing a
//! machine-readable transport should use `explain::render_json` instead of parsing these pages.

use crate::explain::{Entry, Lookup, SearchHit};
use faber_package::io_buf::writeln_buf;

/// Render one resolved lookup result for terminal output.
///
/// The lookup provenance controls whether users see a normal page or an explicit legacy redirect.
/// Alias keys use the normal layout because they are alternate reference vocabulary. Member
/// queries render the parent page with a METHOD section naming the queried member. This formats
/// supplied entries without checking their `canonical` flag or source validity and returns a
/// newline-terminated page. It performs no terminal I/O.
pub fn render_lookup_plain(lookup: &Lookup<'_>) -> String {
    match lookup {
        Lookup::Exact(entry) | Lookup::Alias { entry, .. } => render_canonical(entry),
        Lookup::Legacy {
            entry, canonical, ..
        } => render_legacy(entry, canonical),
        Lookup::Member {
            query,
            parent,
            method,
            documented,
        } => render_member(query, parent, method, *documented),
        Lookup::NormaModule {
            query,
            module,
            member,
            explain_latex,
        } => render_norma_module(query, module, member.as_deref(), explain_latex.as_deref()),
    }
}

/// Lay out a reference page for `norma:<module>` / `faber:<module>` (and optional `.member`)
/// queries, rendering the embedded module's `+++ latex explain` section when present.
fn render_norma_module(
    query: &str,
    module: &str,
    member: Option<&str>,
    explain_latex: Option<&str>,
) -> String {
    let mut out = String::new();
    header(&mut out, module);
    let name = format!("{module} - Norma standard-library module");
    section(&mut out, "NAME", [name.as_str()]);
    section(&mut out, "KIND", ["stdlib / norma"]);
    let short_name = module
        .strip_prefix("norma:")
        .or_else(|| module.strip_prefix("faber:"))
        .unwrap_or(module);
    let binding = short_name.rsplit('/').next().unwrap_or(short_name);
    let syntax = format!("import from \"{module}\" let {binding}");
    section(&mut out, "SYNTAX", [syntax.as_str()]);
    let rendered_explain = explain_latex
        .map(render_latex)
        .filter(|text| !text.is_empty());
    let description = match (member, rendered_explain) {
        (Some(member), Some(explain)) => format!(
            "`{query}` refers to `{member}` in standard-library module `{module}`.\nRun `faber doc {module}` for live signatures, or `faber doc norma` for the full module index.\n\n{explain}"
        ),
        (Some(member), None) => format!(
            "`{query}` refers to `{member}` in standard-library module `{module}`.\nRun `faber doc {module}` for live signatures, or `faber doc norma` for the full module index."
        ),
        (None, Some(explain)) => format!(
            "{explain}\n\nRun `faber doc {module}` for live signatures, or `faber doc norma` for the full module index."
        ),
        (None, None) => format!(
            "`{module}` is a Norma standard-library module.\nRun `faber doc {module}` for live signatures, or `faber doc norma` for the full module index."
        ),
    };
    section(&mut out, "DESCRIPTION", [description.as_str()]);
    out
}

/// Lay out a member reference: the parent type's normal page, then a METHOD section naming the
/// queried member. The section states whether the page itself documents the member, so a
/// mainstream spelling the page does not cover stays a visible miss even though the parent
/// resolved. Supplied data is trusted; no method table or source validity is checked here.
fn render_member(query: &str, parent: &Entry, method: &str, documented: bool) -> String {
    let mut out = render_canonical(parent);
    let status = if documented {
        format!(
            "{query} - `{method}` is documented on the {} page above.",
            parent.term
        )
    } else {
        format!(
            "{query} - the {} page does not name `{method}`; run `faber explain --search {method}`.",
            parent.term
        )
    };
    section(&mut out, "METHOD", [status.as_str()]);
    out
}

/// Render ranked search hits in a stable, tab-separated terminal format.
///
/// Search output is deliberately denser than lookup output: it is meant for scanning candidate
/// entries, not replacing the full reference page. Preserves supplied hit order without
/// ranking/deduplication; an empty slice produces a `No matches.` message. The original query is
/// displayed verbatim, as are entry fields (embedded tabs/newlines are not escaped). The returned
/// string ends with a newline and no terminal I/O occurs. Scores are not printed; they matter only
/// through the order chosen by the caller.
pub fn render_search(query: &str, hits: &[SearchHit<'_>]) -> String {
    let mut out = String::new();
    writeln_buf(&mut out, format_args!("Search: {query}"));

    if hits.is_empty() {
        out.push('\n');
        writeln_buf(&mut out, "No matches.");
        return out;
    }

    out.push('\n');
    for hit in hits {
        let entry = hit.entry;
        writeln_buf(
            &mut out,
            format_args!(
                "{}\t{} / {}\t{}",
                entry.term,
                entry.kind.as_str(),
                entry.category,
                entry.summary
            ),
        );
    }

    out
}

/// Lay out a normal page, falling back to summary text when the body has no visible prose. Only the
/// first source example is shown so lookup output remains a compact reference page.
fn render_canonical(entry: &Entry) -> String {
    let mut out = String::new();
    header(&mut out, &entry.term);
    let name = name_line(&entry.term, &entry.summary);
    section(&mut out, "NAME", [name.as_str()]);
    let descriptor = descriptor(entry);
    section(&mut out, "KIND", [descriptor.as_str()]);
    section(&mut out, "SYNTAX", [entry.syntax.as_str()]);
    if !entry.grammar_rules.is_empty() {
        let rules = crate::explain_grammar::format_aligned_rules(&entry.grammar_rules);
        section(&mut out, "GRAMMAR", [rules.as_str()]);
    }
    let description = description_text(entry);
    section(&mut out, "DESCRIPTION", [description.as_str()]);

    if let Some(example) = first_faber_example(&entry.body) {
        block_section(&mut out, "EXAMPLE", example);
    }

    if !entry.related.is_empty() {
        let related = entry.related.join(", ");
        section(&mut out, "RELATED", [related.as_str()]);
    }

    out
}

/// Keep historical prose/examples visible while making the supplied replacement explicit. The
/// caller, normally registry lookup, is responsible for choosing the correct target.
fn render_legacy(entry: &Entry, canonical: &Entry) -> String {
    let mut out = String::new();
    header(&mut out, &entry.term);
    let name = format!("{} - legacy spelling for {}", entry.term, canonical.term);
    section(&mut out, "NAME", [name.as_str()]);
    section(&mut out, "STATUS", ["Legacy. Not canonical Faber source."]);
    section(&mut out, "USE INSTEAD", [canonical.term.as_str()]);
    let description = description_text(entry);
    section(&mut out, "DESCRIPTION", [description.as_str()]);

    if let Some(example) = first_faber_example(&entry.body) {
        block_section(&mut out, "EXAMPLE", example);
    }

    if !entry.related.is_empty() {
        let related = entry.related.join(", ");
        section(&mut out, "SEE ALSO", [related.as_str()]);
    }

    out
}

/// Keep the taxonomy/category label identical on every normal page, independent of query spelling.
fn descriptor(entry: &Entry) -> String {
    format!("{} / {}", entry.kind.as_str(), entry.category)
}

/// Center a byte-counted 78-column heading when possible; a long title uses a shorter fallback
/// rather than subtracting a larger fixed width. This is not terminal-cell-aware Unicode layout.
fn header(out: &mut String, term: &str) {
    let page = format!("{}(7)", term.to_uppercase());
    let center = "Faber Language Reference";
    let width = 78usize;
    let fixed = page.len() * 2 + center.len();
    if fixed + 2 > width {
        writeln_buf(out, format_args!("{page}  {center}"));
        out.push('\n');
        return;
    }

    let spaces = width - fixed;
    let left_spaces = spaces / 2;
    let right_spaces = spaces - left_spaces;
    writeln_buf(
        out,
        format_args!(
            "{}{}{}{}{}",
            page,
            " ".repeat(left_spaces),
            center,
            " ".repeat(right_spaces),
            page
        ),
    );
    out.push('\n');
}

/// Use a compact NAME synopsis rather than repeating the heading's uppercase manual-page title.
fn name_line(term: &str, summary: &str) -> String {
    format!("{} - {}", term, sentence_fragment(summary))
}

/// Adapt sentence-style summaries to a manual NAME line without changing the remaining casing.
/// Empty summaries yield an empty fragment; final periods and surrounding whitespace are removed.
fn sentence_fragment(summary: &str) -> String {
    let summary = summary.trim().trim_end_matches('.');
    let mut chars = summary.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    first.to_lowercase().chain(chars).collect()
}

/// Render `+++ latex explain` content when present, then use authored comment prose;
/// a code-only body still falls back to summary text so DESCRIPTION is never empty.
fn description_text(entry: &Entry) -> String {
    if let Some(latex) = entry.explain_latex.as_deref() {
        let trimmed = latex.trim();
        if !trimmed.is_empty() {
            return render_latex(trimmed);
        }
    }
    let prose = body_without_code_blocks(&entry.body);
    if prose.trim().is_empty() {
        return entry.summary.clone();
    }
    prose
}

/// Render the reference's small LaTeX vocabulary without changing its stored payload.
pub fn render_latex(input: &str) -> String {
    let mut chars = input.chars().peekable();
    let mut out = String::new();
    let mut verbatim = false;
    while let Some(c) = chars.next() {
        if verbatim {
            if c == '\\'
                && chars
                    .clone()
                    .collect::<String>()
                    .starts_with("end{verbatim}")
            {
                for _ in 0.."end{verbatim}".len() {
                    chars.next();
                }
                verbatim = false;
            } else {
                out.push(c);
            }
            continue;
        }
        match c {
            '$' | '{' | '}' => {}
            '~' => out.push(' '),
            '&' => out.push_str("  "),
            '\\' => {
                let Some(&next) = chars.peek() else {
                    out.push('\\');
                    break;
                };
                if !next.is_ascii_alphabetic() {
                    chars.next();
                    match next {
                        '\\' => out.push('\n'),
                        ',' | ';' | ':' | '!' | ' ' => out.push(' '),
                        '[' | ']' | '(' | ')' => {}
                        _ => out.push(next),
                    }
                    continue;
                }
                let mut command = String::new();
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    if let Some(ch) = chars.next() {
                        command.push(ch);
                    }
                }
                if command == "subsection" || command == "section" {
                    if chars.peek() == Some(&'*') {
                        chars.next();
                    }
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                } else if command == "begin" || command == "end" {
                    if chars.peek() == Some(&'{') {
                        chars.next();
                        let mut environment = String::new();
                        for ch in chars.by_ref() {
                            if ch == '}' {
                                break;
                            } else {
                                environment.push(ch);
                            }
                        }
                        if command == "begin" && environment == "verbatim" {
                            verbatim = true;
                        }
                        if command == "begin"
                            && environment == "tabular"
                            && chars.peek() == Some(&'{')
                        {
                            chars.next();
                            for ch in chars.by_ref() {
                                if ch == '}' {
                                    break;
                                }
                            }
                        }
                    }
                } else if command == "item" {
                    out.push_str("•");
                } else if command == "frac" {
                    // Keep both operands distinct in plain text, including nested formatting.
                    let mut operands = Vec::new();
                    for _ in 0..2 {
                        while chars.peek().is_some_and(|ch| ch.is_whitespace()) {
                            chars.next();
                        }
                        if chars.peek() != Some(&'{') {
                            break;
                        }
                        chars.next();
                        let mut depth = 1;
                        let mut operand = String::new();
                        for ch in chars.by_ref() {
                            if ch == '{' {
                                depth += 1;
                            }
                            if ch == '}' {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            operand.push(ch);
                        }
                        operands.push(render_latex(&operand));
                    }
                    out.push_str(&operands.join(" / "));
                } else {
                    out.push_str(match command.as_str() {
                        "quad" | "qquad" => "  ",
                        "texttt" | "textbf" | "emph" | "text" | "mathrm" | "mathbb" | "mathit"
                        | "mathbf" | "mathsf" | "mathcal" | "mathbin" | "mathtt"
                        | "operatorname" | "left" | "right" | "bigl" | "bigr" => "",
                        "in" => "∈",
                        "to" => "→",
                        "mapsto" => "↦",
                        "leadsto" => "⇝",
                        "sqcup" => "⊔",
                        "cup" => "∪",
                        "sqcap" => "⊓",
                        "subseteq" => "⊆",
                        "times" => "×",
                        "cdot" => "·",
                        "le" => "≤",
                        "ge" => "≥",
                        "ne" => "≠",
                        "mid" => "|",
                        "iff" => "⇔",
                        "equiv" => "≡",
                        "infty" => "∞",
                        "forall" => "∀",
                        "neg" | "lnot" => "¬",
                        "wedge" | "land" => "∧",
                        "bot" => "⊥",
                        "top" => "⊤",
                        "setminus" => "∖",
                        "pm" => "±",
                        "Sigma" => "Σ",
                        "sigma" => "σ",
                        "pi" => "π",
                        "iota" => "ι",
                        "ell" => "ℓ",
                        "partial" => "∂",
                        "sum" => "∑",
                        "prod" => "∏",
                        "bigoplus" => "⨁",
                        "langle" => "⟨",
                        "rangle" => "⟩",
                        "lfloor" => "⌊",
                        "rfloor" => "⌋",
                        "lceil" => "⌈",
                        "rceil" => "⌉",
                        "lvert" | "rvert" => "|",
                        "dots" | "cdots" => "…",
                        "textbackslash" => "\\",
                        "slash" => "/",
                        "bmod" => "mod",
                        "sqrt" => "√",
                        "vec" => "",
                        "uplus" => "⊎",
                        "rightharpoonup" => "⇀",
                        "leftarrow" => "←",
                        "longrightarrow" => "⟶",
                        "longmapsto" => "⟼",
                        "xrightarrow" => "→",
                        "cap" => "∩",
                        "exists" => "∃",
                        "bigwedge" => "⋀",
                        "bigvee" => "⋁",
                        "lor" | "vee" => "∨",
                        "lambda" => "λ",
                        "alpha" => "α",
                        "tau" => "τ",
                        "emptyset" => "∅",
                        "Rightarrow" => "⇒",
                        "triangle" => "△",
                        "otimes" => "⊗",
                        "oslash" => "⊘",
                        "odot" => "⊙",
                        "circ" => "∘",
                        "prec" => "≺",
                        "frown" => "⌢",
                        "pmod" => "mod ",
                        _ => &command,
                    });
                }
            }
            _ => out.push(c),
        }
    }
    out.trim().to_owned()
}

/// Remove every triple-backtick-delimited block, irrespective of language tag, as well as
/// internal corpus-harness metadata sections (`GRAMMAR:`, `EXPECTED OUTPUT:`, `BACKEND:`,
/// `Harness compiles`, `Requires module layout`). Leading indentation is allowed on fences;
/// unmatched opening fences hide the remaining text. Inline markup is retained rather than
/// interpreted as Markdown.
fn body_without_code_blocks(body: &str) -> String {
    let mut out = String::new();
    let mut in_code = false;
    let mut skipping_meta = false;

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_code = !in_code;
            skipping_meta = false;
            continue;
        }
        if in_code {
            continue;
        }
        if is_corpus_meta_heading(trimmed) {
            skipping_meta = true;
            continue;
        }
        if skipping_meta {
            if trimmed.is_empty()
                || trimmed.starts_with("===")
                || trimmed.starts_with("What this teaches:")
                || trimmed.starts_with("Common mistakes:")
                || trimmed.starts_with("See also:")
            {
                skipping_meta = false;
            } else {
                continue;
            }
        }
        if is_corpus_meta_line(trimmed) {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line.trim_end());
    }

    out.trim().to_owned()
}

fn is_corpus_meta_heading(trimmed: &str) -> bool {
    trimmed.starts_with("GRAMMAR:")
        || trimmed.starts_with("EXPECTED OUTPUT:")
        || trimmed.starts_with("BACKEND:")
}

fn is_corpus_meta_line(trimmed: &str) -> bool {
    trimmed.starts_with("Requires module layout:") || trimmed.starts_with("Harness compiles ")
}

/// Preserve logical line breaks inside sections without wrapping or interpreting markup.
/// Empty input still produces the title and separator; empty individual strings add no content
/// line because `str::lines` yields no rows for them.
fn section<I, S>(out: &mut String, title: &str, lines: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    writeln_buf(out, title);
    for line in lines {
        for part in line.as_ref().lines() {
            writeln_buf(out, format_args!("    {part}"));
        }
    }
    out.push('\n');
}

/// Use display-only snippet indentation before applying the manual section's outer indentation.
fn block_section(out: &mut String, title: &str, block: &str) {
    writeln_buf(out, title);
    let block = normalize_faber_block(block);
    for line in block.lines() {
        writeln_buf(out, format_args!("    {line}"));
    }
    out.push('\n');
}

/// Reconstruct snippet indentation with saturating brace counts, not a parser or formatter. Counts
/// braces even inside strings/comments and never rejects unbalanced snippets. Trims authored line
/// indentation; callers must not use this result as a semantics-preserving source rewrite. A
/// leading closing brace reduces indentation before display; the whole line's brace counts then
/// adjust depth for following lines.
fn normalize_faber_block(block: &str) -> String {
    let mut out = String::new();
    let mut depth = 0usize;

    for raw_line in block.trim().lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            out.push('\n');
            continue;
        }

        let leading_closes = usize::from(line.starts_with('}'));
        depth = depth.saturating_sub(leading_closes);

        out.push_str(&"    ".repeat(depth));
        out.push_str(line);
        out.push('\n');

        // Examples are display snippets, not compiler input: saturating arithmetic keeps stray
        // closing braces from turning reference rendering into a source-validation failure.
        let opens = line.chars().filter(|ch| *ch == '{').count();
        let closes = line.chars().filter(|ch| *ch == '}').count();
        let remaining_closes = closes.saturating_sub(leading_closes);
        depth = depth.saturating_add(opens).saturating_sub(remaining_closes);
    }

    out.trim_end().to_owned()
}

/// Borrow the first block beginning with the literal `fab` fence prefix. `None` means no marker,
/// following newline, or closing fence; no language-tag validation occurs.
fn first_faber_example(body: &str) -> Option<&str> {
    let start = body.find("```fab")?;
    let code_start = body[start..].find('\n')? + start + 1;
    let code_end = body[code_start..].find("```")? + code_start;
    Some(&body[code_start..code_end])
}
