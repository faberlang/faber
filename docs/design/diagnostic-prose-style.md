# Compiler Diagnostic Prose Style Guide (`locale/en/pack.toml`)

**Status:** approved 2026-12-01 (operator direction). This style guide establishes the baseline English prose rules for every compiler diagnostic (`[EWI]nnnn`) in `locale/en/pack.toml`, serving as the source baseline for localized packs (`locale/<id>/pack.toml`) and enforced by `scripta/check-diagnostic-prose-style.py`.

## Three-Tier Diagnostic Hierarchy

Compiler diagnostics separate concerns across three complementary surfaces:

1. **`message`** — **what went wrong:** one concise, strictly descriptive lowercase fragment with no trailing period. Designed to read cleanly both standalone and when embedded inside another error message, compact CLI summary, or editor tooltip.
2. **`help`** — **what to change right here:** one concise, actionable lowercase imperative fragment with no trailing period. Never duplicates `message` verbatim and never grows into a multi-paragraph manual.
3. **`faber explain E####` & embedded reference corpus** — **why it works that way + real `.fab` examples** (positive and negative fixtures, renderable in any reader locale).

## Baseline Rules

### 1. Lowercase Fragments, No Trailing Period (`message` and `help`)

- Start both `message` and `help` with a lowercase letter unless the opening token is a code placeholder, punctuation/backtick token, or an explicit proper noun / acronym (`JSON`, `Rust`, `Go`, `WebAssembly`, `CUDA`, `LLVM`, `GPU`, `CLI`, `CPU`, `CLIF`, `WGSL`, `MSL`, `PTX`, `WAT`, `Wasm`, `AIR`, `HIR`, `MIR`, `KIR`, `FMIR`, `FHIR`, `EVM`, `Faber`, `Norma`, `UTF-8`, `UTF-16`, `ASCII`, `Unicode`, `NFKC`, `IEEE`, `NaN`, `BCP-47`, `C-style`, `TOML`, `HTTP`, `TCP`, `TLS`, `URL`, `URI`, `POSIX`, `EOF`, `I/O`, `API`, `ABI`, `FFI`, `JIT`, `SIMD`, `TypeScript`, `JavaScript`, `Swift`, `Python`, `Haskell`, `Odin`, `COBOL`, `Pascal`, `Fortran`, `Zig`, `Metal`).
- End neither `message` nor `help` with a trailing period `.` (trailing `?` is permitted for explicit "did you mean" questions).
- Join multi-clause guidance with `; ` rather than splitting into multiple capitalized sentences.

### 2. Strict `message` vs `help` Separation

- `message` states only the failure condition (never an inline `; use ...` / `; write ...` / `; pass ...` imperative remedy).
- When a diagnostic carries a runtime `{replacement}` or `{expected}` placeholder in `message`, state it descriptively (for example `` `{glyph}` is a retired inner-product operator (replaced by `{replacement}`) ``) while keeping the imperative action in `help` (``write `{replacement}` (U+22C5 DOT OPERATOR) instead of `{glyph}` (U+00B7 MIDDLE DOT)``).
- Every live `[EWI]nnnn` row must carry both a non-empty `message` and a non-empty, actionable `help` (no copy-pasted placeholders such as `"fix the AST construct for lowering"`).

### 3. Uniform Backtick Quoting

- Wrap all code tokens, keywords, types, operators, glyphs, directives, CLI flags, and code-valued `{placeholders}` in `` `backticks` ``.
- Do not wrap code tokens, keywords, or `{placeholders}` in `'single'` quotes (for example write ``expected `]` `` and `` `{discerne}` arm `{name}` ``, never `"expected ']'"` or `"'{name}'"`).
- Reserve `'...'` strictly for literal character examples inside code prose (such as `'a'` or `'?'`), and `"..."` strictly for literal string/directive syntax inside backticks (such as `` `"norma:console"` `` or `` `@ radix lane "{lane}"` ``).

### 4. Locale-Interpolated `{placeholders}` Over Hardcoded Keywords

- `LocalePack::placeholder_value` automatically resolves `{keyword_key}`, `{type_key}`, and `{intrinsic_canonical}` from the active locale pack (after explicit runtime `DiagnosticArg` overrides).
- Use `{latin_key}` placeholders (such as `{sit}`, `{in}`, `{de}`, `{via}`, `{own}`, `{copy}`, `{magnitudo}`, `{itera}`, `{filum}`, `{est}`, `{ex}`, `{vel}`, `{apud}`, `{iace}`, `{dum}`, `{mori}`, `{lista}`, `{textus}`, `{signatus}`, `{fractus}`, `{valor}`, `{fiet}`, `{fiunt}`) in code positions rather than hardcoding English or Latin surface words.
- **Precedence caveat:** `keywords` take precedence over `types` and `intrinsics` during pack placeholder resolution. For the small set of keys whose keyword and type/intrinsic spellings differ in `en` (`cursor`, `inter`, `modulus`, `nega`, `ordinata`, `prima`, `sin`, `vacua`), do not write `{cursor}` when referring to the `iterator` method. Use `{fiunt}` for the generator type.

### 5. Accurate, Explicit Technical Prose Without Leaks

- **Zero raw Latin leaks** in `locale/en/pack.toml` outside `{placeholders}` (except when a diagnostic explicitly names a retired Latin keyword such as `nexum`, `structa`, or `creata`).
- **Compiler terminology is welcome when specific:** Faber is a compiler whose documentation distinguishes `HIR`, `MIR`, `KIR`, and `AIR`; keep accurate compiler terms where they make the error explicit rather than artificially vague.
- **Zero planning/roadmap artifacts:** never expose internal phase numbers (`Phase 04`), prototype names (`EVM spike`), or milestone codenames (`until momentum ships`) in user-facing diagnostics.

## Enforcement

`scripta/check-diagnostic-prose-style.py` runs in validation step 1 (`./scripta/check-static-gates`) and checks every `[EWI]nnnn` row in `locale/en/pack.toml` (runtime `ERRnnn` rows remain outside this gate until aligned with flat codes):

1. Both `message` and `help` are present and non-empty.
2. Both `message` and `help` start lowercase (unless starting with a non-letter, `{placeholder}`, or an allowlisted proper noun / acronym).
3. Neither `message` nor `help` ends with a trailing `.`.
4. Neither `message` nor `help` uses `'single'` quotes around code tokens, multi-character identifiers, or `{placeholders}`.
5. Neither `message` nor `help` contains raw Latin keyword/type leaks outside `{placeholders}` or forbidden planning/roadmap strings.
6. `message` does not contain inline imperative remedies (`; use ...`, `; write ...`, `; pass ...`, `; remove ...`, `; prefer ...`).
