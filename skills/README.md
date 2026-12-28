# Faber Skills & Release Reference Chapters

This directory holds both internal repository skills (`faber/`, `faberlang/`, `parallel/`) and the public **release skills** embedded into the `faber` binary (`release/`).

## Audience Split (`SKILL.md` vs. `README.md`)

Every directory under `skills/release/<skill>/` serves two distinct audiences without duplicating maintenance:

| File | Audience | How it is consumed | Style |
| --- | --- | --- | --- |
| `SKILL.md` | Coding agents / LLMs | Default target of `faber skill read <skill>` (must stay ≤ 16 KiB) | Terse, imperative rules, workflows, and "do / don't" checklists |
| `README.md` | Human readers & PDF Compendium | Renders natively on GitHub; read from the binary via `faber skill read <skill> README.md`; compiled into Part I of *The Faber Language Reference* PDF | Narrative chapter with mathematical motivation, comparison tables, and complete runnable examples |

> **Important:** Do **not** place a top-level `skills/release/README.md` directly inside `skills/release/`. Every `.md` file under `skills/release/` must live inside a named `<skill>/` subdirectory because `embedded_skill_examples_test` reads every file via `faber skill read <skill> <file>`.

## Authoring Rules for `skills/release/<skill>/README.md`

Follow the pilot chapter [`skills/release/faber-errors/README.md`](release/faber-errors/README.md) so every chapter renders cleanly on **both** GitHub and the Tectonic Reference Compendium PDF:

1. **Markdown for structure, LaTeX only for math:**
   - Use standard Markdown headings (`#` for the chapter title, `##` for sections), pipe tables, bullet lists, and fenced ```` ```fab ```` code blocks starting at column 0 (no indented or tilde fences).
   - Use `$...$` for inline math and `$$...$$` for display equations. Do **not** use document-level LaTeX commands (`\subsection*`, `\begin{itemize}`) or custom `\newcommand` macros so GitHub's native MathJax renderer displays every chapter cleanly.
   - Escape literal dollar signs in prose (`\$`) or place them inside inline code spans (`` `$HOME` ``).
2. **Compiler-verified examples (zero drift):**
   - Every ```` ```fab ```` fence must be a complete, self-contained, compiling Faber program — never a fragment (`fab fragment` is forbidden under `skills/release/`).
   - Supported fence contracts enforced by `scripta/check-skill-examples`:
     - ```` ```fab ```` — must pass `faber check` (and `faber test` if the block contains `+++ faber test` or stages a `.proba` file). Required for the first fence in `skills/release/faber/SKILL.md`, which must match `skills/release/faber/hello.fab` byte-for-byte.
     - ```` ```fab run ```` — must pass `faber check` and exit `0` under `faber run`; when the block includes a `+++ text stdout` section, captured stdout must match it verbatim. Use this for output-claiming examples in `README.md` and `IDIOMS.md`.
     - ```` ```fab file=a/b.fab ```` — stages the block at `a/b.fab` (enabling sibling imports; may combine with `run` or `reject=`).
     - ```` ```fab reject=CODE ```` — must fail `faber check` with `CODE` in the diagnostic output. Allowed in `README.md` and `IDIOMS.md` only — never in any `SKILL.md` under `skills/release/`.
   - `crates/faber/tests/embedded_skill_examples_test.rs` automatically runs `scripta/check-skill-examples` against every `.md` file under `skills/release/` and rejects `SKIP` or failing fences.
   - Verify locally before committing:
     ```bash
     python3 scripta/check-skill-examples --faber ~/.faber/bin/faber skills/release/<skill>/README.md
     ```
3. **Division of labor with `faber explain`:**
   - Keep `README.md` focused on the chapter-level mental model, trade-offs, and end-to-end patterns.
   - Point readers to individual construct entries in Part II (`faber explain <term>`, authored in `corpus/reference/**/*.fab` via `+++ latex explain` and `productions = [...]` — see [`corpus/reference/README.md`](../corpus/reference/README.md)) and cite verified diagnostic codes rather than duplicating full syntax tables.
4. **Stay within the embedded skill bundle budget:**
   - Each `SKILL.md` must stay within `MAX_SKILL_MD_BYTES` (16 KiB) and each skill directory's combined embedded files (`SKILL.md` + `README.md` + any companion files) must stay within `MAX_SKILL_TOTAL_BYTES` (64 KiB, enforced by `crates/faber/src/commands/skills_test.rs`).

## Canonical Compendium Chapter Order (Part I)

When assembling Part I of *The Faber Language Reference* PDF from `skills/release/*/README.md`:

1. `faber/README.md` — Language Overview
2. `faber-types/README.md` — Types, Ownership & Numeric Policies
3. `faber-collections/README.md` — Collections, Slices & Ranges
4. `faber-packages/README.md` — Packages, Manifests & Builds
5. `faber-errors/README.md` — Errors and Recovery *(pilot chapter)*
6. `faber-norma/README.md` — Standard Library (`norma:*`)
7. `faber-kernels/README.md` — Shaped Compute Kernels & Devices
8. `faber-ide/README.md` — Editor Integration: LSP and MCP
9. `faber/IDIOMS.md` — Canonical Idioms & Style

Part II is generated from `faber explain --export` (`entries` + `redirects`), and Part III from `export.grammar` (aligned `en`-projected EBNF productions).

## Building the PDF

```bash
python3 scripta/build-reference-compendium.py \
    --faber ~/.faber/bin/faber --out reference.pdf --font-dir <dir with JuliaMono TTFs>
```

The generator reads everything from the supplied `faber` binary (`--version`, `explain --export`, `skill read <skill> <chapter>`), compiles with `tectonic` (Libertinus from its bundle, JuliaMono from `--font-dir` or `FABER_REFERENCE_FONT_DIR`), and writes intermediates to a temporary directory. `--keep-tex` also writes `reference.tex` beside the PDF. A TeX error or a glyph the fonts cannot draw fails the build; overfull boxes are listed as warnings.
