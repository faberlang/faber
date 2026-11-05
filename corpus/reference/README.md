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
