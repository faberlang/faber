# Faber language reference tree

Every exemplum lives at a path derived from its own frontmatter:

```text
corpus/reference/<kind>/<term-slug>/<file>.fab
```

`kind` and `term` come from the header; the slug derives from `term`. The
mapping is deterministic and re-derivable with `scripta/derive-corpus-reference`
(read-only over this tree; `--report FILE` writes the full mapping JSON).
`category` stays metadata and is never a directory level.

## Slug classes

- Word terms: verbatim, `_` → `-` (`si`, `find_all` → `find-all`).
- Glyph terms: the lexer's `TokenKind` name, dasherized — **English-first and
  lexer-sourced** (`↦` → `conversion`, `∷` → `ascription`, `∴` → `therefore`),
  even where the scanner or EBNF still carries a Latin-era name. Word-term
  slugs are the language surface itself and keep today's canonical spelling.
- Type-expression and phrasal terms: lowercase, non-alphanumeric runs → `-`
  (`modulus<u64>` → `modulus-u64`).
- A short, reasoned OVERRIDES table in the derivation script names the rest
  (§ → `text-hole`, behavior-named rounding slugs, …).

## Also in this tree

Corpus-level control files live at the root: `legacy-redirects.toml`,
`excluded-terms.toml` (the `faber explain` registry) and `variant-cells.toml`
(the claimable variant-cell ledger). `measurement/` holds the generated
compat/conversio JSON behind `grammar/*_MATRIX.md` — do not hand-edit.

The single-file invariant stands: every exemplum is checkable with
`faber check`; package fixtures belong in `corpus/product/`. A file owns the
`faber explain` terms it lists in `explains = [...]`; each term has exactly
one owner.

## Authoring `+++ latex explain`

Exempla may carry a `+++ latex explain` section between `+++ toml` and
`+++ faber`. Its LaTeX payload is rendered as terminal text by `faber explain`;
`faber explain --path` retains the verbatim source (never locale-rewritten),
while `+++ faber` stays pure runnable code without leading `#` banner comments.

For language-reference exempla, follow a concise three-part layout (omitting
any subsection that has nothing genuine to add):

1. `\subsection*{Model}` — **WHY** the construct exists, grounded in its
   underlying mathematical or type-theoretic law rather than analogies to other
   programming languages.
2. `\subsection*{Recommended Patterns}` — 1–3 canonical Faber shapes for this
   construct (construct-local idioms; cross-cutting style stays in
   `skills/faber/`).
3. `\subsection*{Common Mistakes}` — 2–4 mainstream-language reflexes paired
   with the compiler diagnostic code they trigger (e.g., `E0730`, `E0870`).

Typesetting note: write Faber glyphs inside `\texttt{...}` (including inside
display math, e.g., `\texttt{⇥}`) so XeTeX/`tectonic` resolves every glyph
through the monospace font (`JuliaMono`).

To surface live EBNF rules directly in `faber explain` (rendered under
`GRAMMAR`, projected into the active reader locale without duplicating
`grammar/sources/source.fg`), list the entry's defining production IDs in
`productions = [...]` in `+++ toml` (distinct from the full coverage trace in
`grammar = [...]`). Every ID is validated against `grammar/sources/grammar.jsonl`.
