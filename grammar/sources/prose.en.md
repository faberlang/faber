Formal grammar for the Faber programming language. This file is the canonical
grammar and spec-commentary surface for the public language; the compiler
(Radix) implements it. The rendered, localized grammar is published on
[the documentation site](https://faberlang.org/en-US/reference/grammar.html).

Documentation contract: runnable language reference programs live in the
language corpus, [`corpus/`](../corpus/), with an optional `+++` header
(`term`, `syntax`, `related`, …). `faber explain` loads the exempla reference
pack from disk. Prefer the language corpus + EBNF for new reference work.

---

## Program Structure

Faber files are raw text peeled before lexing (`+++` sections and TOML headers
sit outside the token grammar). Spaces and tabs are trivia; newlines are not
general trivia. Beyond productions naming `NEWLINE`/`NO_NEWLINE`, the live
parser enforces 10+ same-line guards: `redde` (bare/thread/await returns end at
newline); `cede` await; `iace`/`mori` `si` guards; `adfirma` missing-particle
string checks; unbraced output/extraction expression lists; conversion `via`
hints and trailing-`via` call checks; construction `ex` sources; dotless
`?field`/`!field` (and retired `?.`/`!.`); `MATH_WORD` prefixes; await,
implied-range, and retired prefix/ternary/ASCII-`is` lookaheads; `∴`
trailing-atom checks; unbraced `@` annotations and `@ optio` type modifiers;
`schema` same-line `columna` (`E1671`); and binding/field/import lookahead.
Lexically, `#` comments run to EOL and `/` regex lexing uses one-token
lookbehind without skipping newlines or comments.

Uppercase names are lexical terminals: `FRONTMATTER_DELIMITER` (`+++`),
whole-line `+++ …` section markers/bodies, `ANNOTATION_NAME` /
`ANNOTATION_FIELD_NAME` (annotation identifiers including keywords),
`NON_NEWLINE_TOKEN` (one same-line token from the parser's unbraced-annotation
allowlist, not any token), and `NO_NEWLINE` (same-line constraint).

### File sections (`+++`)

A source file may label parts of itself with section markers. A marker is a
whole line `+++ <format> [<name>] [hash]`, with single spaces between the words.
The markers are:

| Marker | Section |
| --- | --- |
| `+++ toml` | the TOML header; only on line 1 |
| `+++ license <type>` | verbatim license notice, one section per `<type>` (`[A-Za-z0-9._+-]+`, e.g. `+++ license mit`); preserved by `faber format`, ignored by compilation |
| `+++ latex explain` | LaTeX documentation section for `faber explain` (verbatim, ignored by compilation) |
| `+++ faber` | the program |
| `+++ <format> stdin` | input fed to the program by test tooling |
| `+++ <format> stdout` | expected standard output |
| `+++ <format> stderr` | expected standard error |
| `+++ lean model [sha256:<hex>]` | generated Lean 4 model section, optionally freshness-stamped (ignored by compilation) |
| `+++ lean proof` | authored Lean 4 proof section, preserved verbatim by `faber format` (ignored by compilation) |

A stream section's format says how its payload is written and compared:

| Format | Payload | Compared |
| --- | --- | --- |
| `text` | text | under the whitespace rule below |
| `json` | one JSON document | by value: key order and whitespace ignored, arrays in order, numbers by exact decimal value |
| `jsonl` | one JSON document per line | line by line by value; blank lines ignored |
| `base64` | standard Base64, hard-wrapped like email (76 characters) | as exact bytes |

A `base64` marker ends with the SHA-256 digest of the decoded bytes,
`+++ base64 stdout sha256:<64 lowercase hex>`. The compiler checks it; the
error for a missing or wrong digest prints the right one, and the formatter
never recomputes it. A `base64` section over 64 KiB decoded, or with lines wider
than 76 characters, draws a warning: embedded payloads are for test cases, not
an embedded file system. `base64` is how a test checks exact bytes, such as
trailing spaces or a missing final newline, which the text rule ignores.

Every marker opens a section. There are no closers: a section runs to the next
marker line or the end of the file. Each section, and each stream whatever its
format, appears at most once, in any order; the parser accepts any order, except
that the header is always on line 1 and a `license` section appears once per
distinct `<type>`. One empty line immediately before each
marker after the first line is a separator, not section content. Any additional
empty lines before a marker belong to the section above it. The reader removes
exactly the one separator line and preserves the others. Any other line that
starts with `+++` is an error, never lexed. In a Faber section, a `+++` line
inside an open `«…»` or backtick literal is payload; other sections are not
read for literals.

`faber format` writes the header first, then the `+++ license <type>` sections in
their authored order, then `+++ latex explain`, then the program, then tests, then run
fixtures ordered by stream: stdin, stdout, stderr, then S-expression IR sections (`hir`, `mir`, `kir`), then Lean sections (`+++ lean model`, `+++ lean proof`) (keeping an implicit code-first program before trailing sections). Fixture format does not affect
its position, and repeated sections of the same kind keep their order. The
formatter preserves section payload bytes while sorting and normalizing
separators; an unknown kind stays among the same neighbours and is reported.

Where the program is:

- **No markers at all:** the whole file is the program. Most files never use a
  marker.
- **A file that starts with code:** everything before the first marker is the
  program, and sections may follow it.
- **Once a marker has appeared,** the program needs its own `+++ faber` line.
  `+++ faber` is also allowed on line 1, as an explicit start of the program.
- Markers with no program, and an empty program section, are errors.

The legacy header is permanent. A bare `+++` on line 1 opens a TOML header, and
the next bare `+++` ends it and starts the program: exactly `+++ toml` …
`+++ faber`. Sections may follow the program. A bare `+++` anywhere else is an
error; in particular `+++ toml` is closed by `+++ faber`, never by a bare
`+++`. The formatter keeps whichever header form it finds.

`check`, `run`, `build` and `emit` compile only the program section and ignore
the others; programs cannot read any section. Diagnostics point at lines of the
original file. `format` rewrites the program section and writes recognized
sections in the canonical order above, keeping their payload bytes unchanged. Structural
errors are `PARSE052`, with one issue per error (`malformed_section_marker`,
`unknown_section_format`, `unknown_section_name`, `duplicate_section`,
`toml_not_first_line`, `stray_bare_marker`, `marker_inside_legacy_header`,
`toml_closed_by_bare_marker`, `missing_faber_section`, `empty_faber_section`,
`empty_license_section`,
`unterminated_legacy_header`, `byte_order_mark`, `base64_hash_missing`,
`base64_hash_mismatch`, `invalid_base64`); `base64_section_over_cap` and
`base64_line_too_long` are `PARSE052` warnings.

The header is parsed as a generic TOML document in the compiler driver — not
parsed as Faber statements. Authors may attach arbitrary metadata keys; tooling
reads known keys such as `locale`, `edition`, `faber`, `group`, `sectio`, and `[probanda]` via accessors.
The optional `faber` key declares a compiler version requirement using Faber
range syntax: an exact version (`"1.34.0"`), an open-ended minimum
(`"1.34.0 ‥ ∞"` or `"1.34.0 … ∞"`), a half-open range (`"1.34.0 ‥ 2.0.0"`),
or a closed inclusive range (`"1.34.0 … 1.38.0"`). Malformed constraints report
`E1891` and unsatisfied compiler versions report `E1892` before lexing.
`faber` package tooling consumes those package keys. Package authority for
`[package]`, `[paths]`, and `[build]` remains `faber.toml`; conflicting
header values are rejected in package mode.

`faber corpus` feeds a stdin section to the program, then closes stdin, and
compares stdout and stderr sections with the program's output by their format.
Output that is not valid JSON against a `json` or `jsonl` section is its own
failure. For `text`, both sides of a comparison are normalized the same way:
line endings read as LF;
trailing spaces and tabs at the end of a line, blank lines at the start or end
of the section, and the final newline are ignored. Indentation, spacing inside a
line, blank lines in the middle of a section and every other character are
compared exactly. A `text`, `json` or `jsonl` stdin is fed in that normalized
form, with a final newline; a `base64` stdin is fed byte for byte.
Expectations come only from a file's sections; a stream with no section is not
checked.

Example, in spec order: input, expected output, then the program.

```fab
+++ toml
locale = "en"

+++ text stdin
10
32

+++ text stdout
total 42

+++ faber
main {
    mut signed total ← 0
    for ∞ while true {
        let string ∪ none next ← line
        if next ≡ null {
            break
        }
        total ← total + ((next coalesce "") ↦ signed)
    }
    print "total §"(total)
}
```

The legacy form, code first:

```fab
+++
group = "exempla.directiva"
sectio = "smoke"
+++

incipit {}

+++ text stdout
```

Line-start `§` file directives were removed. Put file metadata in the `+++`
header instead. Inside quoted strings, `§` remains the string-template hole
(see **Call and Member Access** below).

### Comma separator law

Every comma position is either required or forbidden. Optional commas do not
exist.

**Item lists** — homogeneous entries inside a bounded header (`lista` literals,
call arguments, parameters, type argument lists, figura lists, field-init
lists, `ordo` members, `discretio` variant lists, JSON members and array
elements, annotation / import / nucleum fields, output statement lists) —
require a comma between adjacent items and forbid one after the last.

**Output words** may be bound (with a warning). If bound, `print(x)` calls
the binding and `print x` is refused.
FABER-2-SUNSET: `print`, `write`, `warn`, `debug`, `read line` are deprecated
legacy forms.
Use `import from "norma:console"`: `console.out ⇇ "§\n"(x)` (`console.err` for
`warn`/`debug`; omit `\n` for `write`), `console.read_line()` for line input.
Bare `read` reads all input. MIR joins with single spaces if all types
support grouped display or the first of two or three is a string literal
(data, not a template). Otherwise it writes each separately.

**Declaration blocks** — self-annotating declarations (statements, `genus`
members, `implendum` methods, `discretio` payload fields) — contain no commas.
Entries are trivia-delimited.

---

## Declarations

Declarations are top-level. A `functio` and the type declarations (`genus`,
`implendum`, `typus`, `ordo`, `discretio`, `schema`) may not appear inside a
block; the parser rejects them there (`declaration_not_top_level`). Methods
live in `genus` bodies. For a local function, bind a closure; for recursion,
use a top-level function.

### Type and name holes

`_` fills a **type-level slot**; `?` fills a **name slot** (operator ruling
2026-11-02). Neither is a substitute for the other. `_` remains the type hole
in `let _ x ← e`, `_ { … }`, `tf32[_]`, and `_ /regex/`; in a
`case _` pattern it remains the match-anything wildcard. `?` is accepted in every positional name slot: a `let` binding, a function or
closure parameter, an array-pattern element, a variant-payload binder, or a loop binder. A name hole binds nothing, cannot be read, may
repeat in one scope, and raises no unused-binding warning. The explicit
mutability/access/constant forms do not turn `?` into a name: `mut ?`, `ref ?`,
and `const ?` are refused by name. Any written loop or carried-reduction binder
opens with `let` or `mut` (`sit` or `varia`); the entire binder series may be
omitted when no values are bound. The old `let _` loop binder, the lone
`let signed _ ← e` binding and the `_` array-pattern element are retired: omit a
discarded loop binder (or write `let ?`), write `let signed ? ← e`, and write
`[?, medius, ?]` for discarded array elements.

### Values and acquisitions

Types have three relevant categories: scalars copy as values; bounded buffers are
explicit inline values that deep-copy and never share; unbounded reference
containers (such as `lista<T>`, maps and sets) may share. Bounded buffers include
fixed and ranged `lista<T, [N]>` / `lista<T, [lo ‥ hi]>`,
`textus[N]`, `ascii[N]`, and bounded queues and stacks.

An acquisition of a bounded buffer from a named place into a binding, field store, construction
field or container-read binding, or a field return, requires an explicit choice.
Returning a borrowed parameter itself likewise requires an explicit acquisition;
owned or copied parameters can be returned as local values. The choices are:
An explicit copy (la `exemplum`, en `copy`) makes an independent deep copy;
an explicit move (la `penes`, en `own`) makes the source dead; or
`de` binds a read-only borrowed view. There is no writable alias in
bindings. Fresh literals, call results and explicit copy expressions need no marker;
function arguments follow their parameter modes (unmarked and `de` borrow
read-only, `in` is exclusive in-out, and move and copy modes echo at the call).
Returning a local at its last use is a move and needs no marker.

A closure cannot capture a bounded buffer from a named place at all: pass it
as a closure parameter instead. Acquisition markers do not repair a capture;
closures otherwise share enclosing scope by reference.
Array elements and spread operands accept `copy` before the element or `sparge`
(en `spread`); a marker on the whole literal does not mark its operands. Other
argument markers (`de`, `varia`, `own`) at elements remain unparsed. The
explicit-value acquisition rule does not change `paginae`, loop or match binders.

### Variables


- `sit` (en `let`) = run-time name, write-once: `sit T name ← e` states the
  type, `sit _ name ← e` infers it. Every declaration writes its type slot;
  `_` is the explicit request to infer, and the type-omitted `sit name ← e`
  (likewise `varia name`, `de name`, `fixum name`) is `PARSE010`
  `binding_type_slot_required`. It may be declared without an initializer and
  assigned exactly once later, then frozen, except a size witness, which needs
  its initializer immediately. `varia` (en `mut`) = writable name
  (reassignable). `fixum` (en `const`) = compile-time constant only, and it goes
  with `=`: a run-time `fixum T name ← e` is `PARSE010` `runtime_const_retired`
  (write `sit`); the same holds for `fixum magnitudo N ← e` (write
  `sit magnitudo N ← e`). `fixum magnitudo N = 64` remains a static size
  constant. The old English spelling `var` is `PARSE010` `var_retired`
  (write `mut`).
- `de T name ← place` (en `ref T name ← place`) is a re-pointable name that
  reads through to a place: the name may be bound to another place, a write
  through it is `E1542` `assign_through_ref`, a scalar type takes no marker
  (`E0739` `scalar_access_marker`), and `copy`/`own` do not belong on it
  (`PARSE010` `ref_local_value_marker`). Over a bounded buffer —
  `lista<T, [N]>` (en `list<T, [N]>`), upper-bounded ranged lists,
  `lista<b8, [N]>`, `textus[N]` (en `string[N]`), `ascii[N]`, and bounded
  `queue<T, [N]>` / `stack<T, [N]>` — `de` is read-only and borrows
  without copying. Until its last use, a source write is `E1535`
  `write_while_borrowed` and an `own` move is `E1537`
  `cannot_move_while_borrowed`. The source unfreezes
  after last use, even in the same block. Return requires a `ref` type
  rooted in borrowed parameters or the borrowed receiver (`E1539`
  `ref_view_escape_return`). Escaping stores are `E1832`
  `ref_view_escape_store`. Closure capture is refused (`E1538`
  `ref_view_escape_closure`); closure escape is not analyzed.
  `sit _ c ← b` inherits and freezes the roots until `c`'s last use.
  Re-pointing (`cur ← other`) requires a source at least as long-lived as the slot.
- `↢` is the await-directed initializer for an ordinary run-time declaration:
  `varia T name ↢ future` or `sit T name ↢ future`. It awaits a `fiet<T>`
  or `fiet<T ⇥ E>`, binds the resolved `T`, and propagates a compatible
  alternate `E`. It is not a general expression operator and cannot target an
  existing place. `fixum`/`const` has no await initializer: compile-time
  constants use `=` only.
- `← await` binds the resolved value, including in array and object
  destructuring declarations. Reassignment and `↤ await` / `↞ await`
  (resolve then convert, with `via` / `⊥`) are planned.
- Use `_` as the type annotation when the initializer determines the type: `varia _ name ← value`
- `sit _ name ← value` is the inferred write-once local; `sit T name ← value` is the typed one
- `sit _ name` (no initializer) is the inferred deferred
  immutable. Assign exactly once before any read.
- Typed `sit`/`varia` initializers accept `↤` (`sit signatus x ↤ "42"`):
  the written type is the conversion destination, then the binding is
  initialized. `varia _`, `sit _`, and untyped destructuring reject `↤` (no
  concrete destination type).
- `fixum T x = e` declares a typed **constant**; at the top of a file
  the same declaration is the module-level constant (next section). `=` states a
  compile-time fact, so `e` is evaluated while compiling (literals, arithmetic
  and the other operators on scalars, module constants, earlier constants) and
  must fit `T` whatever `T`'s overflow policy: `fixum u8 d = 300` is a compile
  error even for `saturating<u8>`. `fixum _ x = 10` infers `signed`. The result is
  an ordinary immutable local of type `T`. For a size, `fixum magnitudo N = 64`
  is its compile-time form; `sit magnitudo N ← e` (en `let size N ← e`) is a
  write-once run-time size witness that may appear in type dimensions. It must
  have an initializer; deferred `sit magnitudo N`, `varia magnitudo N` and
  `de magnitudo N` are not witnesses. The retired `fixum magnitudo N ← e`
  spelling is `PARSE010 runtime_const_retired`. `varia` never takes `=`
  (`varia_compile_time_initializer`), and a value that is not known at compile
  time is stored with `←` (`constant_initializer_not_constant`, E1632).
- Deferred init: `sit signatus x` or `sit x` declares an uninitialized immutable
  slot that must be assigned exactly once before any read; a second assignment is
  rejected. The definite-assignment pass (semantic Phase 3a) enforces this.

#### Sharing on bind (`const` is deep)

A plain `←` bind of an aliasing reference container or genus value into a
writable name shares the source value; `copy` and `own` detach it. This also
applies through an `Option` or alias of a shareable payload. A bounded buffer
from a named place instead requires an explicit acquisition (E1665), including
for `sit` targets and `ex` field binders; see Values and acquisitions. Binding
a shareable payload from a
read-only source (a `sit` or `fixum` local, or a module constant) into a writable
`varia` name is `E1662` `const_shared_into_var`; scalars bind by value and
are always legal.

| Binding (target `varia b`) | `sit` / `fixum` / module-constant source | `varia` source |
| -------------------------- | --------------------------------------- | -------------- |
| `varia T b ← a` | E1665 for a bounded buffer; otherwise E1662 for a shareable payload; scalars bind by value | E1665 for a bounded buffer; otherwise accepted — shareable payloads share, scalars bind by value |
| `varia T b ← copy a` (en `copy`) | accepted — `b` is an independent value | accepted — independent value |
| `varia T b ← own a` (en `own`) | accepted as a takeover; a later use of `a` rejects the bind with E1574 `unmarked_into_own` | same rule |
| `ex a varia x, ceteri r` (en `from a var x, rest r`) | per binder, a bounded-buffer field is E1665; otherwise a shareable field of a read-only source is E1662 and scalar fields bind by value | per binder, a bounded-buffer field is E1665; otherwise shareable fields share and scalar fields bind by value; the `ceteri` binder holds remaining fields as an anonymous record rebuilt from field reads, so it does not trigger E1662; the source evaluates once |

- An immutable target never triggers E1662, but `sit T b ← a` from a named
  bounded-buffer place is still refused with E1665.
- An unmarked or `de`/`ref` parameter source is outside E1662; the borrow
  pass tracks the alias and refuses in-place mutation through it (for example
  `append` on such an alias is `E1503` `imperativus_operator_method_requires_varia_receiver`). Rebinding the alias
  with `←` is always allowed — `←` rebinds a name.
- `own` moves an exclusive source immediately (a later use is E1528
  `use_after_move`); an unmarked or read-only source is tentatively accepted
  as provably dead, and the bind is rejected if the source is used later.

### Module-level constants

A module declares values only as compile-time constants: `fixum T X = e` at the
top of a file (en `const T X = e`), for example `fixum signatus LIMES = 4096`.
It is the same declaration as the block-level constant above,
with `=` stating a compile-time fact, and it is the only top-level value
declaration. Module-level mutable state does not exist: a top-level
`varia`, `sit`, destructuring, or a runtime initializer (`←`, `↤`, `↢`) is a
compile error, E1642 `top_level_binding` — a runtime value belongs in a
function. `varia T X = e` stays `varia_compile_time_initializer`, and a
top-level declaration with no initializer is E0763 `top_level_initializer`.
`fixum _ X = 10` infers `signed` as it does for a local.

**Retired spelling.** The module-level static `generis T X = e` (en
`static T X = e`) no longer exists. A statement-initial `generis` followed by an
identifier or `(`, at the top level or in a block, parses as the old
declaration whole and is reported as `PARSE010 static_decl_retired` (args
`keyword`, the spelling written, and `name`; the help names the `fixum`
spelling); there is no alias period, and the diagnostic stays. `generis`
followed by anything else is an ordinary identifier. In a `genus` body the
same word is the separate `PARSE010 static_member_retired`; the type-level
member is the constant `fixum T X = e` (see Classes). In the postfix callable
modifier slot (after `(...)` and before `→` on functions, methods, closures,
and function types), `generis` (en `static`) is the active allocation-free
callable modifier. In `func_modifier` on `functio` declarations and `genus`
methods, `arena` (same spelling in `en` and `la`) is the contextual postfix
arena-lifetime modifier; it is rejected on `implendum` methods, `nucleum`
declarations, `responsum` declarations, closures, and function types, and it
remains an ordinary identifier elsewhere.

Constants are **immutable and initialized with `=` only**, never `←`.
The initializer must be evaluable at compile time: literals;
arithmetic, comparison, bit, and logical operators on `signatus`, `fractus`,
and `bivalens` scalars, plus `textus` concatenation; references to other
constants (evaluated in dependency order, so a constant may be used before its
declaration — a cycle is `constant_cycle`, E0580); and
collection literals (`lista`, tuples, map construction) whose elements are
constants (only their scalar leaves fold). Anything else is
`constant_initializer_not_constant` (E1632). Decimal widths and `modulus<W>`/`saturatus<W>` values are
not folded, so arithmetic on them is not a compile-time constant today.
Compile-time integer arithmetic is checked (overflow and division by zero are
compile errors: `constant_arithmetic_overflow`, `constant_division_by_zero`),
matching the runner's checked runtime semantics. A value that needs
computation takes a `praefixum { … }` block (en `comptime { … }`), which runs
during the build; it is legal as the whole initializer of an `=` constant, at
module level or at block level (inside any function, method, closure or entry
body), and as a `genus` field default under any modifier. Anywhere else it is
`E1657` `praefixum_outside_constant`. The body stands alone: it may read module
constants but not a parameter or local of the enclosing body
(`praefixum_captures_local`), and inside a generic function, method or genus it
may not mention a type parameter (`praefixum_type_parameter`). A block-level body
is evaluated like a module constant; an inner `praefixum` constant runs before
the one that contains it, and a cycle through a site is `constant_cycle`.

**Build-time file embed, `insere` (en `embed`).** An `=` constant at
module level or block level, or a `genus` field default under any modifier
(`fixum` constant member, `sit`, `varia`), may take `insere "path"` as its initializer
instead of an ordinary expression:
`fixum textus LICENSE = insere "LICENSE.txt"`. `insere` is contextual (the
parser claims it in expression position when directly followed by a string
literal; any other use of the spelling is an ordinary identifier). Lowering
admits it only as the whole initializer of such a constant or field default;
anywhere else (`x ← insere "p"`, a call argument, a `redde` value) it is `E1637` `insere_outside_constant`. The path is package-relative, resolved against the nearest ancestor `faber.toml` (or the source file's own directory when none exists); an absolute path or a `..` escape is rejected, and a missing file is a compile error. The file is read once, at build time — it is a build input, like the source itself. The declared type decides how the bytes land: `textus` requires valid UTF-8 and fails to build otherwise; `lista<b8>` reads the raw bytes unconditionally. The result type follows the slot: a `_` slot, or no slot, is `E1641` `insere_type_required`, and any other concrete slot type is `insere_type_invalid`.

### Functions

- Generic lists put type parameters before sizes; a type parameter after a size is `type_param_after_magnitudo`. Float constraints use `fractus F` (en `float F`), admitting concrete `float[E, M]` and `float[S, E, M]` and named widths; bare `float` is refused. The [types] word marks a constraint only before an identifier: `<float>` alone names a type parameter. Decimal constraints use `decimalis D` (en `decimal D`, witnesses `d64` and any concrete `decimal[W, S]` / `decimal[S]`; bare `decimal` and non-decimal types are refused with `decimal_param_type_arg_not_decimal`). Integer constraints use `signatus I` (en `signed I`, witnesses concrete `signatus[W]` for `W ∈ 2..=65535`, including `i8`..`i512`) and `insignatus U` (en `unsigned U`, witnesses concrete `insignatus[W]` for `W ∈ 1..=65535`, including `u8`..`u512`); bare `signatus` / `signed`, `insignatus` / `unsigned`, plus policy and ranged integers, are refused (`signed_param_type_arg_not_signed`, `unsigned_param_type_arg_not_unsigned`). Raw-bits constraints use `bits B` (la `bits` too, witnesses `bits[1]`..`bits[64]` including `b8`..`b64`; others are `bits_param_type_arg_not_bits`). Like `fractus`, they are markers only before an identifier. Numeric parameters allow type defaults (`= f32`, `= d64`, `= i32`), not `implet` bounds. Defaults must trail (`generic_default_not_trailing`).
- The `exitus` function modifier takes an identifier or a non-negative integer literal; the entry-point `exitus` (below) takes an expression.

### Statement and callable bodies

`if`/`elif`/`else`/`for`/`case`/`default` (including bound patterns
and guards), and named `fn`, `kernel`, and class methods after the full signature,
take a block, `then <stmt>` / `ergo <stmt>` (one full statement), or `∴ <expr>` (exactly one
expression). The latter means `then return <expr>` (`ergo redde <expr>`);
void return is `then return` / `ergo redde`, not bare `∴`. Explicit bodies
precede bodyless exemptions. `catch`/`cape` ownership and positions are unchanged.

Value-producing `reduce` (including glyph and carried forms), `sort`, and `scan`
take a block or `∴ <expr>` = `{ return <expr> }`. Sort's key body is optional;
scan's head clauses remain required.

### Closures

Anonymous closures use `functio (...)` (en `fn (...)`) followed by a lexical block, `ergo <statement>` (en `then`), or `∴ <expression>` which returns the expression. A void return uses `ergo redde` (en `then return`).

- Return syntax: `→` declares the normal success type. A bodyful function with no `→` is effect-only (`vacuum`) and must not contain `redde`. Closures may infer their result from closure-local returns or an expression body.
- Recoverable alternate-exit syntax: `⇥` declares the error-channel type. It can appear after `→ T` or alone on an effect-only failable function or closure. A closure body that uses an escaping `iace` must declare its own `⇥ E`; it cannot inherit the enclosing function's error channel. A local `fac { ... } cape err { ... }` may catch `iace` without an enclosing `⇥`. A failable function call (`→ T ⇥ E`) inside a `⇥`-declaring function propagates to the function's alternate exit without a `fac`/`cape` wrapper, mirroring how bare `↦` conversio and `iace` throws already behave; the call lowers to Rust `?`. A closure must still declare its own `⇥` to propagate a failable call — the enclosing function's error channel does not cross the closure boundary.
- In a signature, `⇥` only ever names an error type (`→ T ⇥ E`). It never carries a value. The `⇥` type is the payload; the value that travels is the compiler-owned carrier `erratum<T>` (en `error<T>`), a builtin generic genus with one field `payload: T`, like `fiet<T>` and `fiunt<T>`. `⇥ T` means the channel carries `erratum<T>`, and `⇥ erratum<T>` is written only for a nested carrier (mechanical expansion, no special diagnostic). `cape` (en `catch`) binds the payload `T`, never the carrier, and a form that binds the carrier is not built. The catch-all channel is `ignotum` (en `unknown`), which accepts every error with no `@ conversio` row and needs the ordinary narrowing to read back, while `quilibet` (en `any`) is the reduction keyword and stays a non-canonical alias of the same primitive, never the catch-all spelling. An `@ conversio` row is written on the payload types and is one direct (source, destination) pair.
- Parameter access markers live in the type position: `de`/`ref` (read), `in`/`mut` (mutate), `own` (consume), and `copy` (duplicate then own). The retired parameter-prefix slot is not part of the grammar; `ex`/`from` remains the import/iteration/extraction token identity.
- Call-site access markers: an argument passed to a parameter declared `mut` / `own` / `copy` carries the same marker at the call (en `mut` `own` `copy`; la `in` `own` `copy`), as in `bump(mut a)`, `eat(own a)`, `dup(copy a)`; the read marker `ref` (la `de`) is optional and may be written explicitly. This applies to every call of a function with a source signature, top-level or in a class/genus, and to a method's arguments (`obj.run(mut src)`); the receiver carries no marker. Calls through function values and closures are checked against the modes in the function type. Built-in, intrinsic, and provider methods are exempt from parameter-echo checking; on compiler-owned intrinsic methods (such as `list.append(copy x)`, `list.insert(i, copy x)`, `queue.append(copy x)`, `map.put(k, copy x)`), `copy` deep-duplicates the argument value before the call (with the same scalar `E0739` and non-duplicable refusals as value-side `copy`), `own` transfers a whole local binding, `ref` is optional, and `mut` is rejected (`E1551`) because intrinsic methods do not mutate their arguments. The one exception is the `axis` marker: the built-in reductions and row operations (`t.sum(axis n)`, `t.mean(axis n)`, `t.logsumexp(axis n)`, `rms_norm(axis n, ...)`, `layer_norm(axis n, ...)`, `softmax(axis n)`, last axis only) require it, and a bare integer in that position is `E1547 axis_marker_required`, an `axis` before any other argument is `axis_marker_unexpected`. `axis` is a second kind of marker beside those four: they say how a value is passed, this one says what a number means, and the kind is kept to two words: `axis` for a call's arguments and `size` (la `magnitudo`) for the explicit arguments of a call's generic list (`mk<signed, size 4>(xs)`), which says an argument is a size and not a type. `size` follows the same echo rule as `axis`: a callee that declares a `size` parameter is called with the `size` marker, a bare natural, shape or size name in that list is `E1570 size_marker_required`, and `size` on a callee that declares no `size` parameter is `size_marker_unexpected`. A parameter declares it before its type (`axis signed a`), the call echoes it (`t.mean(axis 1)`), and inside the callee the parameter is an ordinary `signed`; `axis n` names the axis that is reduced over. The explicit form `reduce via sum from t at [i, j] per i` names the axis that is kept. A missing marker is `E1550 call_marker_missing`, a different marker is `call_marker_mismatch`, and a marker on a read-only parameter (other than `ref`) is `call_marker_on_read_only`. A temporary passed to a `mut` parameter is `E1504 mut_argument_not_writable`; a fresh value is accepted for `own` and `copy` with the matching marker. Call-site `copy` is a plain echo of the parameter marker. Parameters take no `var`/`const`; the marker says what the callee may do. An unmarked or `ref` parameter is read-only, a `mut` parameter writes the caller's value (a `mut` tensor parameter may also be rebound whole by `←` on the host; inside a kernel use `⇇`), and an `own` or `copy` parameter is always writable by the callee (method call, field store, reassignment, element store; an `own` tensor parameter may be rebound whole). Only a whole local binding may be passed as `own`: a field or element, an unmarked parameter, a module constant, or an `itera` binder is `E1564 own_argument_not_local_binding` / `own_argument_unmarked_parameter` / `own_argument_module_constant` / `own_argument_loop_binder` (`copy b.xs` is fine and does not kill `b`). After `eat(own a)` the name `a` is dead: a later use is `E1529 use_after_own`, blamed on the call argument (an unmarked source gets a copy suggestion); `moved_in_loop` and `moved_name_captured_by_closure` cover loops and closures; an exclusive (`own`/`copy`) source keeps `use_after_move` at the later read; a fresh value (`eat(own make())`) is always fine.
- Post-name marker on fields: `sponte` (optional slot; retired on params)
- `ceteri` marks rest parameter
- Ordinary `functio` declarations and genus methods require bodies. Signature-only methods belong in `implendum`. The one exception is a top-level `functio` or a genus method marked `@ nondum`, which may omit its block (see `nondum_functio_decl`, `nondum_method_decl`).
- `errata NAME` is a legacy runtime-injected `ignotum` local, and `iacit` is a legacy marker with no current semantic effect. Neither declares the typed alternate-exit contract. New failable APIs should use `⇥ E`; whether either legacy modifier should survive is unresolved.
- A closure lexical block can contain an ordinary `fac` statement with a `cape` handler.

### Classes

A `genus` is a struct with methods. It holds data, its methods act on that
data, and it satisfies contracts through `implet`. It is not a self-contained
object that owns its own construction and process: a value is built with a
construction literal (`Genus { field ← value }`).

- **No class inheritance.** Inheritance was removed: there is no `sub`
  (extends) clause and no `abstractus` genus. Shared behaviour comes from
  contracts (`implendum` + `implet`) and from composition — a field holding
  another value. The old spellings are rejected with a migration diagnostic.

- **No static methods.** A `genus` declares instance methods only. A function
  about a type is a top-level function in the type's file, reached through the
  import alias. A type-level member is a `fixum` constant, never a method.
- **A newtype is a one-field `genus`.** There is no separate newtype
  declaration. Units that need arithmetic wait on operator overloading.
- **No macros and no user derive.** What you read is what runs. Code
  generation, when a project needs it, is an external step before the build.
- **No extension methods and no retroactive conformance, for now.** A type's
  methods and its `implet` contracts are declared on the type itself. Code
  elsewhere cannot add either. Allowing it would need coherence rules, and is
  revisited together with the contract features that are deferred.
- **Contract bounds on type parameters.** `functio maior<T implet Orderable<T>>(T a, T b) → T`
  bounds a *callable's* type parameter to witnesses that declare that
  contract. Several bounds on one parameter join with `∩` only
  (`<T implet Orderable<T> ∩ Equatable<T>>` — never a comma there; a comma
  starts the next parameter). The bound is checked, and its methods become
  callable inside the bounded body, only on a `functio`/method type parameter
  (`generic_bound`); the same clause parses on a `genus`/`typus`/`discretio`/
  `implendum` type parameter but is rejected there
  (`implet_bound_on_type_declaration`) — those declarations state contracts
  through the genus's own `implet` clause instead (below). Every generic
  contract is written with its type arguments in full — `Orderable<Persona>`,
  `Orderable<T>` — never a bare name (`implet_contract_arity` on a mismatched
  count). Satisfaction stays nominal: a witness must declare the bound
  itself.

- **Copy with changes.** `Genus { field ← value, … } ex source` builds a new value: the braced fields override, and every other field is copied independently of `source` (a collection or nested value is duplicated, not shared). Both `Genus { … }` and `Genus { … } ex source` are legal only where every instance field of `Genus` is visible (`E1648` `member_private_construct` / `E1644` `member_interna_construct` if any field is `@ privata` outside the defining module or `@ interna` outside the defining package). `ex` must start on the closing `}`'s line — a line-leading `ex` is instead the extraction statement (`ex p sit x, y`). Exactly one source is legal (`construction_source_repeated` on a second same-line `ex`); the source must be the same genus type as the constructor. A labelled record takes the same suffix (`record<label: T, …> { field ← value } ex source`, or a bare `{ field ← value } ex source` at a destination record type): the source must be the same record type, every omitted label is taken from it, and unchanged tensor and collection fields are **shared** with the source rather than duplicated (record fields are read-only, so the sharing is not observable). `sparge` was removed from construction literals; it stays for lists and calls.

### Kernel declarations

The canonical kernel declaration uses the `nucleum` head (en `kernel`), not
`functio` (operator ruling 2026-10-30):

`nucleum name<T>(T value) laxus → T { redde value }`

`kernel_decl` takes the ordinary function name, generic parameters and parameter
list, then function modifiers, at most one `kernel_mode`, the optional `→`
return and `⇥` error clauses, and a required body. The mode is `laxus` or
`intutus` (en `relaxed` or `unsafe`); omission selects the default tier. The
former `fragment` mode is retired: `kernel name(...) fragment` and legacy
`@ kernel fragment` / `@ kernel { fragment = true/false }` (la `nucleum` forms) are
rejected as `PARSE018:nucleum_fragment_mode_retired`. Use `kernel` for a
dispatchable entry or `fn` for a shared helper. A standalone `@ fragment` is
an unrelated annotation and remains unknown unless a user contract declares
and binds it.

The head reuses the existing `nucleum` keyword identity in every reader locale.
It is claimed contextually only before a declaration-name/header shape:
ordinary identifier uses and `nucleum(...)` calls are not reserved. Visibility,
`@ radix` and other annotations still stack before the head. `@ conversio`
(en `@ conversion`) must accept that head or refuse it by name. There is no
post-signature `functio name(...) nucleum` form. The keyword and legacy heads
describe the same function internally, with the existing kernel flag, tier,
parameter syntax, lowering and target contracts; this adds no HIR family,
launch form or capability.

**Accepted legacy form:** `@ nucleum` followed by `functio` (en `@ kernel fn`),
including its tier forms, remains accepted. Ordinary formatting
preserves the chosen head; only an explicit format/convert normalization may
rewrite the annotation form to the keyword head. A declaration carrying both
the kernel annotation and the keyword head is a named error, never a silent
merge.

A kernel runs at one of three ordered safety tiers (operator ruling 2026-10-28).
`nucleum name(...) { ... }` is the default tier.
`nucleum name(...) laxus { ... }` (en `kernel name(...) relaxed { ... }`) adds
approximate `/` and `sqrt`, fast transcendentals, flush-to-zero and float
reassociation. `nucleum name(...) intutus { ... }` (en
`kernel name(...) unsafe { ... }`) includes `laxus` and also drops the index
checks the compiler cannot prove, so an out-of-range access is undefined
behaviour. The mode words are contextual to the kernel signature (or to the
accepted legacy annotation); `relaxed` and `unsafe` remain ordinary identifiers
elsewhere. A second tier word is `duplicate_nucleum_tier`, an unknown word
`unknown_nucleum_tier`, and a tier on anything but a kernel function
`nucleum_tier_non_kernel`.
`faber run --safe`, `faber build --safe` and `safe = true` under `[device]` in
`faber.toml` run every kernel at the default tier; they can only lower a tier
and no environment variable controls them.

**Kernel range proofs.** In `thread lane`, a coordinate for extent `E` is in
`[0, E − 1]`. A size-generic local keeps `[0, E]`; its `i32` fit is a launch
condition. `for range a ‥ b step s` gives `[min(a), max(b) − 1]` when `s ≥ 1`
is proven: a positive step only skips values. A lane body's own extent proves
its size generic positive; other unproven steps stay unknown. Arithmetic keeps
symbolic bounds and records portable-envelope conditions. A size divisor is
nonzero only inside a lane domain carrying that extent; otherwise the existing
divide-by-zero refusal remains.

### Annotations

Legacy tier annotations are `@ nucleum laxus` and `@ nucleum intutus` (en
`@ kernel relaxed` and `@ kernel unsafe`). Empty braced kernel records remain
valid. The retired fragment forms (`@ kernel fragment` and
`@ kernel { fragment = true/false }`, with corresponding `nucleum` spellings)
produce `PARSE018:nucleum_fragment_mode_retired`; use `kernel` for dispatch or
`fn` for shared helpers. A standalone `@ fragment` is an unrelated annotation
and is unknown without a user contract; graphics stages use manifest-bound
annotation contracts.

The `lane` clause of the legacy `nucleum` annotation (`@ nucleum lane "x"`,
braced `@ nucleum { lane = "x" }`) was removed (K7): the compiler rejects it
with `nucleum_lane_removed`. The sugar accepts a tier modifier; the braced kernel record is empty. `@ radix lane` is a different annotation
and is unaffected.

Braced records (`@ optio { binding = verbose, … }`) are canonical and end at
`}`. Unbraced annotations follow two live rules: bare markers (visibility,
conversion, route, bare kernel, or empty `@ name`) require a raw `NEWLINE` or
EOF before the next token; payload-carrying unbraced forms accept only the
parser's `is_annotation_arg` token allowlist (identifiers, `_`, strings,
numbers, `π`, `, ( ) → ⇥ < > : . = ←`, and payload keywords, plus same-line
`typus <type>` on `@ optio` and up to two same-line strings on deprecated
directives) and stop at `NEWLINE`, `@`, or declaration/block-start lookahead
(`{` or the 13 declaration-start keywords: import/entry/test/type/binding/
callable/class/interface/enum/union heads). Promoted sugar and braced forms
lower to `HirAnnotation`; unpromoted forms keep raw tokens.

**Annotation contracts:** `@ annotation` (la `@ annotatio`; optionally `@ annotation { target = fn }`)
marks a top-level `genus` as a compile-time annotation contract. Ordinary genera
are not annotation schemas. Applications use `@ ContractName { field = constant }`
and resolve through local declarations or imported file-interface exports.
Resolved applications lower to `HirAnnotation` with `contract_id: Some(DefId)`
and constant field values. A contract defaults to `target = fn` and may opt in
to `target = field`; attaching a `target = fn` contract to a class field is
refused. Payload scalars are `textus`, `signatus`, `fractus`, and `bivalens`
(optional via `sponte` or `T ∪ nihil`). Web, HTTP, controller, and framework
route families are not compiler-owned; they are built as libraries, from
annotation contracts or on top of `@ responsum`. The one exception is
`@ responsum` itself: it is the compiler-owned serving half of `ad` (see
Capability Calls).

User annotations are metadata and never change what a program means. A contract
bound in its declaring library's target manifest may select that target's
emission form for the annotated declaration. Any other annotation that changes
compilation is compiler-owned. Unbound contracts, and every other target, stay
metadata only. Compiler-owned annotations that change compilation include
`@ json`, `@ responsum`, and `@ radix`.

**JSON genera:** `@ json` on a `genus` is a compiler-owned data-model contract,
not a generic annotation schema. Fields must be JSON-safe (`textus`, `ascii`,
`signatus`, `fractus`, `bivalens`, `instans`, `nihil`, `lista<T>`,
`tabula<textus, T>`, nullable `T ∪ nihil`, or another `@ json genus`). Field
metadata `@ json { nomen = "wire_name" }` changes the emitted object key used by
`value ↦ valor`, `value ↦ json`, and `json ↦ Genus`; JSON text remains a Norma
wire operation such as `json.pange(value ↦ json)`.

- `@ radix` is **compiler-reserved**: every form under it is compiler-owned
  metadata, not an application surface, and may change with the compiler.
  The historical morphology-stem meaning is retired; morphology remains a
  source naming discipline, not compiler-generated conjugation. The family
  (`radix_annotation` plus the braced records) is:
  - `@ radix lane "air"` / `"mir"` / `"hir-direct"` (braced
    `@ radix { lane = "air" }`) on top-level functions for explicit
    compiler-lane routing; unsupported lane/target combinations reject with
    diagnostics instead of being ignored.
  - `@ radix backward "name"` on an `air`-lane function names the generated
    reverse-mode gradient companion; it is valid only paired with
    `lane "air"`. An `air`-lane function may call `table.gather(ids)` with a
    run-time rank-one `tensor<u32, [n]>` ids operand (static `n`); an
    out-of-range id traps in MIR execution. Native StableHLO/XLA clamps
    out-of-bounds gather indices and drops out-of-bounds scatter updates; portable
    programs must supply in-range indices. The companion's
    table gradient is the compiler-generated scatter-add, so repeated ids
    accumulate and unselected rows stay zero.
  - `@ radix typus T in A B …` (braced `@ radix { param = T, allowed = A, … }`)
    restricts the type parameter `T` of the annotated declaration to the listed
    domain.
  Any other directive after `@ radix` is rejected (`unknown_directive`).
- `@ verte` defines codegen transformation (method name or template)
- `@ nondum [TARGET] ["REASON"]` marks a declaration as present in an interface but unavailable for the target; without a `TARGET` it is unavailable on every target. On a top-level `functio` or a genus method the block may be omitted (`@ nondum "pending host dispatch"` then the signature alone): the function is declared, exported and re-exported, any use of it (a call, a call through an imported namespace or name, or the function taken as a value; for a method, a call through an instance, `self`, or an imported genus) is refused with `E1439 nondum_function_for_target`, and no backend emits it; the genus's other methods are unaffected. A signature-only `functio` without `@ nondum` is `PARSE012`
- `@ cli "NAME"` marks an `incipit` entry as a CLI program
- `@ imperium "NAME"` marks a function as a CLI command entry point
- `@ optio NAME ...` defines a CLI option; use `typus bivalens` for boolean flags
- `@ operandus [ceteri] TYPE NAME ...` defines a CLI positional argument
- `@ futura` and `@ cursor` are retired posture annotations (`PARSE010 future_annotation_retired` / `cursor_annotation_retired`); write `fiet` / `fiunt` after the function parameters.
- Callable posture words are recognized in the signature slot after modifiers and
  before `→`/`⇥`/body: `fiet` (async), `fiunt` (generator), or `flumen`
  (asynchronous stream); bare means synchronous finite. The retired two-word
  posture `fiet fiunt` is rejected with `E0282`. (`fiunt T` is a synchronous generator: a call to it has type `fiunt<T>`,
  not `lista<T>`; collect with `gen() ↦ lista<T>`)
- `@ publica` marks a declaration for the file's importable (export) surface; `@ interna` marks it package-internal (same-package importable only); `@ privata` is an explicit module-private marker. Unmarked top-level declarations are module-private by default; a declaration mixing distinct visibility tiers is rejected with `E1495` (`conflicting_visibility`)
- `@ protecta` is reserved and rejected with a semantic diagnostic; it has no package, subclass, or sibling-file visibility meaning
- `@ doc` is not an annotation. Comments are the documentation: a line comment attaches forward to the declaration it precedes, and there is no doc marker.

- `implet` = implements (conformance to an `implendum` contract), written
  with the contract's type arguments in full
  (`genus Persona implet Orderable<Persona>`).
- Every `genus` member declares exactly one of `sit` (en `let`) / `varia` (en `mut`)
  / `fixum` (en `const`); there is no default — an unmarked field is a parse error: PARSE010
  `field_modifier_missing` (D5c). The `discretio` shared-field position
  (`union_member`) keeps today's unmarked form (fork F7 held).
  `sit T x`: per instance, set only in
  a construction literal (`Genus { field ← value }`), never reassigned;
  `Genus { … } ex p` copies it unchanged, independent of visibility
  (`@ privata` + `sit` is legal). `varia T x`: per instance, reassignable.
  `fixum T X = …` (en `const T X = …`): the type-level constant, one per type,
  compile-time and read-only, with the same `=` initializer as a module or
  block constant (foldable expressions, `praefixum`, `insere`). It is read
  through the type name (`Tab.X`); a store to it, through the type name, `ego`
  or an instance, is `E1498` (`assignment_to_const_member`), a missing `=` is
  `PARSE010` `const_member_requires_initializer` and `←` is
  `const_member_assign_initializer`. A write to a
  `sit` field outside a construction literal is `E1500`
  (`assignment_to_fixum_field`). The retired `generis` (en `static`) member
  word is `PARSE010 static_member_retired` (there is no alias) and `de` (en
  `ref`) is `ref_field_refused`. The former `nexum` field modifier is removed
  and rejected with a migration diagnostic.
- `genus` members are public by default. `@ privata` on a member is module-scoped: accessible to the type's own methods, same-file functions, and co-located `+++ faber test` sections, and hidden outside the defining file; `@ interna` is package-scoped: accessible anywhere in the defining package and hidden outside it. A construction literal `Genus { … }` and update `Genus { … } ex p` are legal only where every instance field of `Genus` is visible (so external callers cannot bypass module-level constructors or update a public field while leaving private state stale). Reading, writing, calling, or constructing with an inaccessible member from outside its allowed scope is `E1649`/`E1650`/`E1647`/`E1648` for private members, or `E1645`/`E1646`/`E1643`/`E1644` for internal members, respectively; `@ publica` on a member is a redundant-annotation warning `W0047` (`redundant_member_publica`), an error when warnings are denied.
- A type may refer to itself: `discretio Expr { Adde { Expr sinister, Expr dexter } }`
  and `genus Nodus { Nodus ∪ nihil next }` need no keyword and no box type.
  Values have reference semantics, so the indirection is implied; a backend
  that stores fields inline inserts it on the fields that close a type cycle.

### Interfaces


`implendum` is the **contract** construct: signature-only methods for `implet`
(gerundive of *implere* — that which must be fulfilled). Import namespaces are
`.fab` file boundaries; exported declarations live at file top level.

A contract has no default method bodies. Default bodies would make a contract
an abstract base class without fields. Behaviour shared by every implementer
is a top-level function that takes the contract type. Contract inheritance (a
contract that requires another), associated types, and retroactive
conformance are deferred.

**The one ordering contract, `Orderable<T>`.** Norma declares it (`norma:order`) as an ordinary `implendum` with one method, `compare(T other) → signatus`: negative, zero, or positive when `self` sorts before, with, or after `other`. A `genus` opts in by naming itself (`implet Orderable<Persona>`); satisfaction stays nominal. The compiler recognizes the contract by a mark on its declaration, never by its name: `@ radix contract "ordering"` (C2). That mark is what lets the contract drive language-level behaviour a plain `implendum` cannot: **`≺ ≻ ≼ ≽` on a conforming type call its one `compare`**, so the glyphs and `compare` can never disagree; **`signatus`, `fractus`, `textus`, and `instans` conform without any code** (integers by value, floats by IEEE 754 totalOrder so NaN sorts above every number — the bare comparison glyphs on `fractus` stay IEEE, where NaN compares `falsum`; text by Unicode code point; instants by time); and **tuples order lexicographically** when every element conforms. There is no contract tower and no default method: a bound generic uses the contract the same way, `functio maior<T implet Orderable<T>>(T a, T b) → T`. `@ radix` stays reserved for compiler-owned metadata; an application must not write it, and today `"ordering"` is the only recognized role.

### Type Aliases


### Enums


`ordo` (an enum) and `discretio` (a tagged union) are **data only**: a
`functio` member inside either body is a parse error (`sum_type_function`,
recovered so parsing resumes at the next member), and an `implet` clause on
either header is a parse error (`sum_type_implements`) before the body is even
read. Shared behavior over an `ordo`/`discretio` value is an ordinary
top-level function that takes the type, the same posture `implendum` already
uses for contract default bodies.

An `ordo` converts without user code. A member's discriminant is the
authored number, or the previous member's number plus one; the first member
defaults to `0`. A string-valued member has no discriminant.

- `Ordo ↦ signatus` — the member's discriminant; infallible.
- `signatus ↦ Ordo` — the first member whose discriminant equals the value;
  failable when none matches (`⊥` default, or `textus` propagation).
- `Ordo ↦ textus` — the member's name; infallible.

Other conversion pairs involving an `ordo` fall through to the ordinary
`unsupported_conversio` rejection.

A registered `@ conversio (A, B)` also serves `a ↦ B` for a program's own
error types (see Annotations): a direct (source, destination) pair only, never
auto-composed into a chain, and a missing row fails closed.

### Tagged Unions


Shared fields come first, before every variant. The first shared field must open
with an annotation — `@ commune` (en `@ shared`) in practice — and the fields
after it join the same region with or without one; a bare `T name` before any
annotation reads as a variant. A variant may not redeclare a shared field
(`union_variant_redeclares_shared_field`).

Variant lists are an item list: comma required between variants, forbidden
after the last. Payload fields inside a variant are a declaration block
(genus-style, no commas).

**Union overlap access:** a call, read, or write on a field/method name
through a union (`discretio` or `∪`) value type-checks when **every**
constituent exposes it with the **same declared type**, then dispatches per
the value's actual member at runtime — access is not restricted to a common
supertype shape. A constituent that lacks the name is `union_member_not_common`;
when every constituent has it but the declared types disagree, it is
`union_member_differs` (each constituent's type is named in the diagnostic).

### Relational Schemas (experimental)

**Experimental** (`census-types`). `schema Name { columna T name … }` declares a
relational heading naming only the columns read (extra source columns stay
invisible). Each `columna` takes a type (`T ∪ nihil` for nullable), a name, and
optional `: sourceName` alias. No commas are used; a single inline column on the
header line (`schema S { columna signatus id }`) is permitted, while
`columna columna …` or a second `columna` on the same line after `columna T name`
is rejected at parse time with `E1671` (`PARSE010:schema_nested_column`). Methods
(`schema_method`) and `implet` (`schema_inheritance`) are also parse errors.

### Computational Spaces and Typed Points (planned)

**Planned** (`@status planned` on `spatium_decl`, `space_*`, and `punctum_type`; parser AST and lowering follow in later tasks). A `spatium` declaration defines a finite, typed configuration or coordinate space (`spatium_decl`), and `punctum<S>` names a valid point inhabited by that space (`punctum_type`).

**Core contextual reader spellings.** All space and point words are tokenless contextual keywords (except `axis`, which already carries a token identity in parameter/argument mode slots) and remain ordinary identifiers outside their grammar slots:

| Canonical (`la`) | English (`en`) | Owning grammar slot | Preserved outside slot |
| --- | --- | --- | --- |
| la `spatium` | en `space` | statement-initial `spatium_decl` (`spatium Name ...`) | `c.space()` text predicate, variables, calls (`space(x)`) |
| la `punctum` | en `point` | `punctum<S>` in type position; `punctum<S> { ... }` constructor head | variables, fields, class `Punctum`, calls (`point(x)`, `point<T>(x)`) |
| la `sine` | en `without` | negative `space_constraint` inside `spatium` or `space_refinement` | variables, parameters, members |
| la `cum` | en `with` | positive `space_constraint` inside `spatium` or `space_refinement` | lockstep `itera` / `reducta` pairing, multi-subject `discerne` |
| la `axis` | en `axis` | `space_axis_decl` inside a `spatium` body | parameter marker (`axis signed a`), call marker (`t.mean(axis 1)`) |

**Declarations (`spatium_decl`).** A space either declares axes, constraints, and methods inside `{ space_member* }`, or binds a derived domain expression after `=`:

In English:

```fab
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3

    fn samples() → size ∴ edge * edge * channels
}
space Patches = Patch<size 16>
space Small = Patches { with edge ≼ 4 }
```

And in Latin:

```fab
spatium Patch<magnitudo Side> {
    axis magnitudo edge ∈ [2, 4, 8]
    axis magnitudo channels ∈ [1, 3, 4]

    cum Side % edge ≡ 0
    sine edge ≡ 4 et channels ≡ 3

    functio samples() → magnitudo ∴ edge * edge * channels
}
spatium Patches = Patch<magnitudo 16>
spatium Small = Patches { cum edge ≼ 4 }
```

Inside a `spatium` body, `axis` introduces a finite coordinate axis (`axis magnitudo edge ∈ [2, 4, 8]` or `axis T name ∈ domain`), `cum` introduces a positive constraint predicate, `sine` introduces a negative constraint predicate, and `functio` methods compute derived quantities over the axes (`magnitudo` is admitted as a coordinate and return type there).

**Typed points and constructors (`punctum_type`, `typed_constructor`).** `punctum<S>` is a `base_type` whose parameter is a `space_expr`. In expression position, `typed_constructor` accepts `punctum<S> { field_list }` when braced field initializers immediately follow `>`:

```fab
let point<Small> cfg ← point<Small> { edge ← 4, channels ← 1 }
```

In Latin:

```fab
sit punctum<Small> cfg ← punctum<Small> { edge ← 4, channels ← 1 }
```

A generic function call `point<T>(x)` is followed by `(`, not `{`, so it remains an ordinary call expression (`call_expr`), and `point(x)` remains an ordinary identifier call.

**Derived domain expressions and set algebra (`space_expr`).** Space expressions combine spaces using specialization, refinement, Cartesian product (`×`), intersection (`∩`), union (`∪`), set difference (`∖`, `U+2216` SET MINUS), and finite function spaces (`→`). Precedence from tightest to loosest is:

1. **Postfix specialization / refinement** (`S<...>`, `S { ... }`) — left-associative postfix chain (`space_postfix_expr`). A refinement block opens on the same line (`NO_NEWLINE '{' space_constraint+ '}'`) and accepts one or more `cum` / `sine` clauses across lines without commas (`S { with ... without ... }`).
2. **Product (`×`)** — left-associative (`space_product_expr`).
3. **Intersection (`∩`)** — left-associative (`space_inter_expr`).
4. **Union (`∪`) and Difference (`∖`, `U+2216`)** — same precedence level, left-associative (`space_union_expr`).
5. **Function space (`→`)** — right-associative. `D → C` denotes total functions from `D` to `C`; `A → B → C` groups as `A → (B → C)`.

Binary operators (`×`, `∩`, `∪`, `∖`, `→`) permit multiline continuations (trailing operator, leading operator on a continuation line, or parenthesized grouping):

```fab
space Domain =
    (Patch<size 16> {
        with edge ≼ 4
        without edge ≡ 4 and channels ≡ 3
    } × Batch)
    ∩ Allowed
    ∪ Fallback
    ∖ Excluded
```

**Point patterns and loop binders.** Iterating over a space reuses the existing `itera_stmt` coordinate and binder slots:

- **`let p`** (`sit p` via `itera_binding` `name_slot`): binds each valid `punctum<S>` value (`for from Patches let p { ... }`).
- **`let [e, c]`** (`sit [e, c]` via `array_pattern` in `itera_binding` and `array_destruct`): destructures a point's axis coordinates in declaration order (`for from Patches let [e, c] { ... }`, or `let [e, c] ← p`; `?` discards an axis).
- **`at [i, j]`** (`apud [i, j]` via `apud_clause`): names the point's coordinate/index slots alongside a binder (`for from Patches at [i, j] let p { ... }`).

**Contextual preservation.** Overlapping spellings keep their existing readings outside space-specific grammar positions:

```fab
# `×` in expressions remains 3-vector cross product; `∪` / `∩` in types remain type union / intersection
let vf32[3] perp ← a × b
type Pair = Readable ∩ Seekable
type MaybeInt = signed ∪ none

# `axis` in parameters/calls, `with` in lockstep loops, and text `.space()` keep their meanings
fn reduce_axis(axis signed dim, tensor<f32, [4, 4]> t) → tensor<f32, [4]> ∴ t.mean(axis dim)
for from xs with ys let x with y { ... }
let bool ws ← ' '.space()
```

### Identifier Naming

Faber has no globally reserved words. Keyword ownership is contextual per
spelling: a keyword claims only its owning grammar slot. Every user-chosen
name slot accepts every keyword spelling — declaration names, parameters,
members, binding targets (`fixum`/`varia`/`sit` patterns and captures),
import aliases, and loop/iteration bindings. Type-name slots stay out.

Outside a spelling's owning contexts, that spelling may be an `IDENTIFIER`.
An owning context may itself be effectively global when its production
applies everywhere a statement or expression may begin. Builtin claims
(`lege`/`lineam`/`scriptum`/`vacua`, value literals `verum`/`falsum`/`nulla`/`NaN`,
the receiver `ego` (`self` in `en`), and the scribe family at statement start)
are defaults, not reservations: a live value binding of the same spelling wins
in scope. Inside a method, binding the receiver spelling shadows `ego` with
`W0038`; outside a method, unbound `ego` reports `E0615`.

Radix still emits globally reserved tokens for some spellings and selectively
reinterprets them as identifiers. That is transitional implementation behavior;
it does not replace the contextual language rule above.

Mixed-case lower-initial names are syntactically accepted but not
Faber-preferred for language, stdlib, host routes, or compiler-owned intrinsic APIs.
Prefer one word. If one word cannot carry the meaning, use snake_case only in
rare cases. If neither shape works, the method probably does not belong in the
core surface unless it is critical. Stdlib encode/decode uses the
mechanical verb trio `pange` / `solve` / `tempta` across modules. The public
text library is `norma:text`.

Built-in words are lower case and translated per locale: keywords, built-in
types, methods, reduce operators and the conversion policy words (the `via`
hints `hex` / `bin` / `oct` / `be` / `le` / `code` and the rounding words
`floor` / `ceil` / `half_even` / `trunc`) are all lower-case spellings owned
by the installed pack's lexicon. Union variants are TitleCase. Enum member
case is the author's choice.

### Modules (`regio`)


`regio NAME` (en `module NAME`) optionally names the file. It is legal only as the file's very first declaration, before any import or other statement, and at most once (a second `regio` is `module_declaration_duplicate`; one that is not first is `module_declaration_misplaced`). The spelling is contextual: `regio` is claimed only in that leading, statement-initial position immediately followed by an identifier, so it stays an ordinary identifier everywhere else (a field, a local, a parameter named `regio`).

The declared name does two jobs. It is the file's **default import name**: `importa ex "library:geo"` binds `geometria` when that file declares `regio geometria`, instead of the last path segment. Two imports that would default to the same name are a compile error; alias one with `ut`. There is no warning when the declared name differs from the file's own name — the name is never visible on the import line — but an explicit alias (`importa ex "library:geo" geo`) is always available.

It is also the **module doc anchor**: the comment block directly above `regio` (with no blank line between) is the file's module documentation, replacing the older "first block in the file" rule. A file without `regio` keeps today's behaviour on both counts: the default import name is the last path segment, and the leading comment block attaches forward to whatever follows it.

### Imports

Canonical source-string imports use the module's path-derived default name or introduce a chosen binding with `sit`; selective members use the ordinary flat object-pattern shape:

```fab
importa ex "hono" sit Hono
importa ex "norma:chorda"
importa { ex = "norma:json/solve", ut = solve_mod }
importa ex "norma:consolum" sit consolum
# Kernel manifest glob.
importa ex "faber:*" sit faber
# Selective imports (values and types).
importa ex "norma:consolum" sit { dic ut output, funde ut output_bytes }
```

`importa ex "path"` binds the module under its default name; `importa ex "path" sit name` chooses the module binding. A name that equals the default may be omitted. The brace form binds exported members into local bindings; an `ut` alias changes only the local name. The parser accepts the older unmarked name, `NAME ut X`, `* ut X`, and `fixum` member-selector tails for one migration window; formatting writes the canonical `sit` forms.

A record import needs its `ex = "…"` source (`missing_import_source`), and `omnia` cannot be combined with `nomen` or `ut` (`mixed_wildcard_and_named_import`).

The five record field names are reader-pack keywords like the rest of the surface: the `en` reader spells `ex`, `visibilitas`, `nomen`, `ut` and `omnia` as `from`, `visibility`, `name`, `as` and `all` (`import { from = "norma:text", name = text, as = t }`), and every other pack spells them with its own words. A field word from another locale is `PARSE050 wrong_locale_import_field`, not `unknown_import_field`.

The `privata` import marker was removed (VM-U3); an import without a marker does not re-export, and `publica` is the re-export marker. Missing named binding defaults to the last import path segment when it is a valid, non-conflicting identifier. If the inferred name is invalid or collides with an existing top-level binding, use `sit` with an explicit module binding.

**Selective imports** create ordinary immutable local bindings. The pre-`ut` identifier names an exported member in the imported file; the post-`ut` identifier is the caller-owned local binding; the imported file interface supplies the complete type. A member may be a value (a function or constant) or a type declaration; the syntax is the same for both. The bindings obey ordinary local-binding rules (duplicates, shadowing, lints), are locale-resolved through the imported module, and are never re-exports. Wildcard members cannot mix into the list.

`importa ex "faber:*" sit faber` is kernel-specific sugar: the glob lives
inside the import path string and expands the released binary's kernel manifest
into `faber.<module>.<verb>` calls. It is not a wildcard re-export and does not create a runtime aggregate value.

---

## Types


- Declaration parameters (`genericParams`) and applied arguments (`typeArguments`) are distinct grammar categories. Applied arguments admit nested types and static `figura` values. `typeArguments` still admits `NATURAL`.
- A call-site argument list (`callTypeArgs`) carries each explicit size argument behind the `size` marker (la `magnitudo`), the way the call echoes `axis` and `mut`/`own`/`copy`: `take<size 2, size 2>(a)`, `construct<signed, size [4]>(xs)`, `f<size n>(x)`. The grammar still parses the bare forms (a natural, a bracketed shape, a dimension term such as `n + 1`) so the checker can name the missing marker: a bare natural, shape, dimension term or caller `size` name in a call list is `E1570 size_marker_required`, and a `size` argument on a callee that declares no `size` parameter is `E1571 size_marker_unexpected` (one past the declared `size` parameters is an arity miss, `wrong_number_of_type_arguments`). The list binds by marker: a `size` argument binds the next `size` parameter of the callee and an unmarked argument the next type parameter, the two cursors advancing independently, so `mk<signed, size 4>(xs)` binds `fn mk<T, size N>` and a list of only `size` arguments (`construct<size [4]>(xs)`) leaves every type to inference. The operand decides the binding time: `size 4` and `size [2, 3]` are compile-time witnesses and a shape travels as one argument (`tensor.construct<signed, size [4]>(xs)`, checked against its store as a scalar size is: `tensor<signed, [5]>` is `E0899 incompatible_tensor_index`); `size n` of an in-scope integer stays the run-time extent described above, checked at its store; `size D` of a caller `size` parameter forwards it. A shape inside a call list holds natural literals only: a `_` hole, a name, a run-time lift or a nested term in it is `size_shape_dimension_unsupported`, and `size [..]` outside a call's list is `size_shape_outside_call_args`. An unmarked name or `_` stays a type there; the callee decides which type parameter it binds.
- **Associated-size projections.** An interface declares a bodyless `const size D` (la `fixum magnitudo D`); a class explicitly implements the interface and supplies a natural literal or forwards its own size parameter. A callable type parameter must carry that declared interface bound: matching shape alone is not evidence. In an intersection, a declaration in any bound is sufficient, including repeated bounds or the same row in multiple bounds. Checked nominal metadata supplies the witness; a forwarded witness retains its identity symbolically, without a shape solver, zero synthesis, or fallback. For example, separately in English:

  ```faber
  interface Measured { const size D }
  class Fixed implements Measured { const size D = 4 }
  class Box<size N> implements Measured { const size D = N }
  class Slot<size N> {}
  fn consume<size N>() {}
  fn use<M implements Measured>(Slot<size M.D> slot, tensor<f32, [M.D]> dims) → signed {
      consume<size M.D>()
      return size M.D
  }
  ```

  And in Latin:

  ```faber
  implendum Mensuratum { fixum magnitudo D }
  genus Fixum implet Mensuratum { fixum magnitudo D = 4 }
  genus Arca<magnitudo N> implet Mensuratum { fixum magnitudo D = N }
  genus Locus<magnitudo N> {}
  functio consume<magnitudo N>() {}
  functio utere<M implet Mensuratum>(Locus<magnitudo M.D> locus, tensor<f32, [M.D]> dims) → signatus {
      consume<magnitudo M.D>()
      redde magnitudo M.D
  }
  ```

  `M.D` is one atom within tensor and bounded-capacity brackets, for example `list<f32, [M.D]>` (la `lista<f32, [M.D]>`). Explicit applied arguments and calls require `size M.D` (la `magnitudo M.D`); an unmarked projection in a size argument is `E1570 size_marker_required`. A value read requires the same marker; bare `M.D` there is `E0505 name_not_value`. An unbounded type parameter reports `E1931 assoc_size_param_unbounded`; a bounded parameter whose interfaces do not declare the member reports `E1932 assoc_size_member_unknown`. Ordinary fields, concrete class constants, qualified types, and numeric type-parameter members keep their existing interpretations.
- **Generic policy arguments (`via V`).** A declaration may abstract a policy parameter (`policy_param ::= 'via' IDENTIFIER`) with an optional scoped domain and an optional bare-member default (`via P ∈ MyEnum = summa`, `via P ∈ [a, b] = a`, mirroring `magnitudo N = 4`). A written `∈` domain resolves during lowering to its member set: a named `ordo` supplies its variants and a written `[a, b]` list supplies its members. Lowering rejects a duplicate list member (`policy_domain_duplicate_member`), an unknown or non-enum named domain (`unknown_type`) and a default outside the resolved domain (`policy_arg_outside_domain`); bounded function calls check concrete arguments for membership (`policy_arg_outside_domain`) and require forwarded policy domains to be subsets (`policy_domain_not_subset`); an unbounded forwarded policy cannot satisfy a bounded parameter. Inside a generic body, a bounded policy parameter supports compile-time dispatch by its bare parameter name (mirroring `magnitudo P`): statement dispatch `discerne P { casu a { ... } casu b { ... } ceterum { ... } }` (reusing `discerne_stmt` with bare member names, `casu a aut b`, `casu _`, or `ceterum`; qualified paths, literals, and bindings are `policy_dispatch_pattern_invalid`) and compile-time boolean predicates `P ≡ a` / `P ≢ a` (valid in `si`, value conditionals, and boolean expressions). Member names in dispatch arms and predicates are always bare identifiers checked at definition time against `P`'s domain (`policy_arg_outside_domain`; unbounded `via P` is `policy_dispatch_requires_domain`); `discerne P` is checked for exhaustiveness over all domain members at definition time (`missing_cases` unless every member is covered or `casu _` / `ceterum` is present; `discerne omnia P` forbids catchalls); and specialization folds `discerne P`, `P ≡ a` / `P ≢ a`, and dead branches in concrete clones before host and device codegen. Policy parameters remain non-runtime and keep their value-position refusal (`name_not_value`) outside these dispatch forms. Unbounded callee parameters retain the locale policy vocabulary check. The tensor `rope` and `softmax` policy rows also require forwarded domains to be subsets of their respective admitted words; unbounded forwarding is rejected. A call supplies the policy inside its angle list as `via <word>` (`policy_arg ::= 'via' (IDENTIFIER | '_')`): `call<via sum>(...)`, `call<size K, via asc>(...)`, `call<via V>(...)` forwarding a caller's policy parameter. The hole spelling `via _` is the policy inference hole, carried through generic arguments as an inference variable solved from initializer/expected or call-argument witnesses: an unsolved hole is refused (`E0706 policy_hole_unsolved`; never falling back to a default), conflicting witnesses are refused (`E1719 policy_hole_conflict`), a hole in a parameter or return signature is refused (`policy_hole_in_signature`; declare `via P` explicitly), and a bare `_` in a policy slot is `policy_hole_requires_via` directing the author to `via _`, mirroring `size _`. A policy modifier is only ever an angle-list argument; the trailing form `call(...) via sum` is `call_trailing_via_policy`, so trailing `via` keeps its meanings on `↦` / `↤` / `↠` / `↞` conversions, `conversio_tail`, and the `reduce via` / `scan via` / `sort via` heads. Policy words are bare words: `<via ∑>` does not parse as a policy. Tensor method rows fix their own words and order: `x.rope<size D, via interleaved | half>` defaults to `interleaved`, admits `half`, and reports `rope_generic_order` when `<via …>` precedes `<size …>`; `x.softmax<via full | causal>()` and `x.attention<via full | causal>(k, v, scale)` default to `full`. Attention reserves `full` until implemented and requires an explicit `f32` scale. For cached attention, append runtime `i32` arguments `valid_len, query_pos`; K/V shapes set cache capacity. `.rope_half` and `.softmax_causal` are retired (`rope_half_retired`, `softmax_causal_retired`).
- **Indexed operations.** `src.gather(ids)` gathers rows with rank-one `tensor<u32, [n]>` IDs, producing `[n, ..]`. Static-axis forms `src.gather(axis k, ids)` and `dst.scatter(axis k, ids, src)` take a compile-time axis and rank-one `tensor<i32, [n]>` or `tensor<u32, [n]>` IDs. Gather replaces `dims[k]` with `n`; scatter returns the destination shape. Scatter defaults to overwrite (no `via replace` / `via set`); policies are `dst.scatter<via sum | product | max | min>(axis k, ids, src)`. AIR admits literal axes; bare or misplaced `axis` is rejected. The interpreter and clif-jit gather in ID order and scatter in lane order: overwrite keeps the last duplicate, reductions fold from the destination. MIR traps on out-of-bounds gather and scatter indices (`tensor gather id N is out of range for table rows V`). StableHLO/XLA clamps out-of-bounds gathers and drops out-of-bounds scatter updates; portable programs must use in-range indices. The KIR device path lowers static-axis gather/scatter and legacy axis-zero `TensorScatterAdd`; indexed scatter scans IDs in logical order per output lane. Its separate bounds stage checks IDs even for empty results.
- Bounded `lista`, `queue`, `stack`, `textus` and `ascii` use bracketed capacities, not width markers; bare `queue<T, N>`, `stack<T, N>`, `textus<N>` and `ascii<N>` are `E0594 capacity_needs_size`, and bare list counts are `E0657 list_count_needs_size`. The capacity hole is `[_]`; bare `_` is `E0593 capacity_hole_requires_size`, while `_` in a type slot remains a type hole. Width markers such as `i32` and `f32` stay the separate `widthTypeSugar` production below.
- **Convert hints are not type arguments.** A hint (`hex` / `bin` / `oct` / `be` / `le` / `code`) is a `via` clause on the `↦` conversion, never a further argument of the target type (see Runtime conversion). The retired spellings are parse errors with a pointer at the clause: a hint as a further type argument of a scalar head (`ascii<N, hex>`; the wrapped numeric heads `signatus<W, hex>` and `fractus<f64, be>` are rejected whole as `numeric_wrapper_retired`, see Sized primitives) is `conversio_hint_type_argument`, and a bracketed hint tail after the target (`lista<b8, 16><le>`, `vector<u32, [4]><be>`) is `conversio_hint_tail_argument`. Only scalar heads are checked, so a user type named like a hint stays a legal argument of a collection target (`↦ lista<code>`).
- Type arguments admit the hole forms: `lista<∪>` infers a heterogeneous element union and `tabula<K, ∪>` a heterogeneous value union; `lista<_>` keeps the monomorphic single-inhabitant hole.
- Explicit generic call-site lists use the same `typeArguments` production: `id<_>(x)` is a type hole (equivalent to omitted `id(x)` for a one-param callee), and mixed lists such as `both<_, textus>(a, b)` are legal. Arity stays exact (`both<_>` is still one argument). `∪` in that list is rejected (`explicit_union_type_arg_unsupported`): a callee type param is a monomorphic witness slot.
- `labeledTypeArgument` is the optional label prefix on `iuncta` type arguments only (`iuncta<gx: f32, T>`; mixed labeled/unlabeled legal). A label in a non-`iuncta` list (`f<gx: T>(x)`, `lista<gx: T>`) is a parse error. Absence is the only unlabeled form; there is no `_: T` spelling. Keyword spellings are legal labels under the contextual law (`iuncta<fixum: A>`).
- Labels are unique within one tuple type.
- The tuple type is spelled `iuncta<…>`, not `(K1, K2)`. Parentheses already
  mean grouping, function types, parameters, and calls. Every other compound
  type is `name<args>`, and tuple labels come from the same type-argument
  machinery.
- Labels are erased from type identity: `iuncta<gx: A, B> ≡ iuncta<A, B>` for assignment, `≡`/`↦`, unify, and every emitter.
- Bracket index on a tuple requires a literal integer (`i[0]`); every element is reachable by position, labeled or not. Non-literal index expressions stay rejected. Positions are brackets only — no `.0`.
- Member-by-label (`i.gx`) requires that label to be present on the receiver's `iuncta` annotation.
- `iuncta` element slots admit `_` (monomorphic hole, solved element-wise from the single position witness) and reject `∪`. A wanted union element is declared with binary cup (`iuncta<f32, textus ∪ nihil>`). `lista<∪>` / `tabula<K, ∪>` keep heterogeneous-union behavior. Labels compose with holes (`iuncta<loss: _, T>`).
- `ratio` type arguments require a label for every element, labels are unique, `_` is admitted as a monomorphic element hole, and `∪` is rejected in an element slot. A `ratio` has no positional or bracket access, and it has no structural equivalence with another ratio or a genus; fields are accessed by label only.
- Arrays are written `lista<T>` (unbounded, shipped). Postfix `T[]` is not accepted. `lista<T, [N]>` is the shipped bounded form; see Generic Collections.
- `de`/`in`/`own`/`copy` mark ownership on the type they prefix: one union member, or a standalone `∪` hole. In type position `(` opens a function type, not grouping: `(A ∪ B)` is a parse error (`PARSE001`). Put the marker on the member (`de A ∪ B`).
- Two hole kinds share the `holeType` production. `_` is the monomorphic hole ("infer exactly one inhabitant type"); the standalone `∪` is the union hole ("infer a finite multi-member union"). Both are legal wherever a base type is: bindings, returns, params, fields, and type arguments (`lista<∪>`, `tabula<K, ∪>`, `→ ∪`).
- **Lone-`∪` rule:** a `∪` hole consumes the whole type expression — any following `∪` is a parse error (`A ∪ ∪`, `∪ B` rejected, issue `unexpected_cup_after_union_hole`). `_` keeps today's behavior and may still appear as a binary-cup member (`_ ∪ B`).
- **Binary-cup disambiguation:** `∪` between two non-hole types remains the inline value-union operator (`A ∪ B`, nullable `T ∪ nihil`); the hole reading applies only when `∪` stands alone in a base-type position.
- Inline union `T ∪ U` (cup) for ad-hoc value unions; `T ∪ nihil` is the canonical nullable type form (lowers to Option<T>).
- Inline intersection `T ∩ U` (cap) is the nominal type intersection: `type Reversible = Readable ∩ Seekable` names the conjunction, and the implements clause accepts `∩` as the same separator as the comma (`class A implements Readable ∩ Seekable` ≡ the comma list). `∩` binds tighter than `∪` (`A ∩ B ∪ C` is `(A ∩ B) ∪ C`); nested intersections flatten like unions. Intersection operands are nominal-only (interfaces/structs; aliases resolve through) — primitive operands are rejected at lowering. Implements slots admit `∩` only: `∪` or a hole in an implements position is a parse error (disjunctive conformance is not a checkable contract).
- Signature clauses stay explicit: `_` and a standalone `∪` are rejected in return (`→ _`) and error-channel (`⇥ _`) positions; both holes stay legal in local binding slots (`const _ v`, `const ∪ v`).
- Unions are parsed as a flat member list; duplicates and `nihil`-only cases are diagnosed in semantic lowering.
- `sponte` is a declaration marker (post-name on fields), never a prefix on types.
- Qualified type paths such as `terminus.Terminus` name a type through an
  imported namespace binding. The prefix must resolve to a namespace; the final
  segment must resolve to a type-bearing declaration.
- There is no runtime reflection. Types are compile-time facts. Serialization
  goes through conversion (`↦ json`, `↦ valor`).

Function types enable higher-order function signatures:

```fab
functio filtrata((T) → bivalens pred) → lista<T>
functio compose((A) → B f, (B) → C g) → (A) → C
functio apply((signatus) → signatus ⇥ textus op, signatus n) → signatus ⇥ textus
```

### Primitive Types

| Faber      | Meaning |
| ---------- | ------- |
| `textus`   | Unicode string |
| `textus[N]` | shipped; bounded Unicode string (en `string[N]`); `N` is a compile-time capacity (`NATURAL`, `magnitudo` parameter, static `const size`, or affine/division term). `textus[_]` (en `string[_]`) is the capacity inference hole. Single-scalar elements of `textus` (`s[i]`, `s.apud(i)`, `s.accipe(i)`, `s.cursor()`) have exact type `textus[1]` (en `string[1]`). Transitional `textus<magnitudo N>` / `textus<magnitudo _>` remains accepted and re-emits as `textus[N]` / `textus[_]`. |
| `ascii`    | ASCII-only string |
| `ascii[N]` | shipped; bounded ASCII string; `N` is a compile-time capacity. `ascii[_]` is the capacity inference hole. Single-scalar elements of `ascii` (`a[i]`, `a.apud(i)`, `a.accipe(i)`, `a.cursor()`) and single-byte ASCII literals (`'x'`) have exact type `ascii[1]`. Transitional `ascii<magnitudo N>` / `ascii<magnitudo _>` remains accepted and re-emits as `ascii[N]` / `ascii[_]`. |
| `forma`    | captured template + params |
| `signatus`  | integer (default `i64`) |
| `modulus<W>` | en `wrapping<W>`; modular word, signed or unsigned (N7e); a store reduces modulo 2^W |
| `saturatus<W>` | en `saturating<W>`; saturating integer; a store clamps at both ends of W |
| `exactus<W>` | en `trapping<W>`; the trapping policy spelled out: the same type as the bare marker `W`, and a store traps when the value does not fit |
| `inf` | the unbounded integer: a width marker in the `signatus` family with no upper or lower bound, spelled `inf` in every locale (no keyword). `inf`, `exactus<inf>`, `modulus<inf>` and `saturatus<inf>` (en `trapping<inf>`, `wrapping<inf>`, `saturating<inf>`) all name this one type; the wrapped `inf` is retired. **Shipped:** the type, big literals, the join, store and conversion rules, exact run-time arithmetic, and the host-only rejections, on the MIR runner, Rust, TypeScript, Go and Python, in part on the Racket (`sexp`) target, and on Haskell as native `Integer`. Swift carries it through `FaberRuntime.Magnus` and fails closed with a named diagnostic on the forms it does not lower; LLVM and Wasm have no unbounded carrier and fail closed with a named diagnostic. Metal, WGSL and AIR never carry it; see The unbounded integer `inf`. |
| `fractus`  | float (default `f64`) |
| `bivalens` | boolean |
| `nihil`    | null |
| `vacuum`   | void |
| `numquam`  | never |
| `ignotum`  | unknown |

Bare `textus` / `ascii` are unbounded; their bounded forms take one bracketed capacity `textus[N]` / `ascii[N]` (or `[_]` to infer capacity from a same-family witness; transitional `textus<magnitudo N>` / `textus<magnitudo _>` remains accepted during migration). Bare `_` in an angle-bracket count slot is refused by `capacity_hole_requires_size` and remains the type hole in type slots. Bare `ascii` is not a hole.

## Character classification

A single-scalar text value (`textus[1]` or `ascii[1]`) supports zero-argument Boolean methods `.digit()`, `.letter()`, `.space()`, `.upper()`, `.lower()`, `.control()`, and `.ascii()` (English and Latin identity spellings; no underscores). These are methods, not `is` pseudo-types. `.digit()` is Unicode general category `Nd` only (Arabic-Indic and fullwidth digits match; superscript digits and Roman numerals do not); `.letter()` is `Alphabetic`, `.space()` is `White_Space`, `.upper()`/`.lower()` are `Uppercase`/`Lowercase`, `.control()` is `Cc`, and `.ascii()` is exactly U+0000–U+007F. Bare `textus`, bare `ascii`, and `textus[N]` / `ascii[N]` with `N ≠ 1` do not expose these methods.

Capacities and extents are buffer bounds, so their values may arrive at compile time or at run time (`magnitudo` means one
thing everywhere; gpu-reset rule 11). Binding-time support depends on the type and target; see the type descriptions here and the target capability matrix rather than treating run-time bounds as universally unavailable. For dense tensor shapes, an explicit `size` lift can bind an extent at run time, and the extent is checked at the store that observes it. Type parameters, element types, numeric widths, tensor rank and layout, `vector` and `matrix` register shapes, and `atomic<T>` stay compile-time; a whole-shape `_` must still resolve its rank at compile time.

**A byte string is `lista<b8>`**: the list of raw
bytes; it is not a list of numbers, so `lista<b8>` converts to `lista<u8>`
only with an explicit `↦` and never widens to `lista<signed>` or `lista<b16>`.
`ascii[1]` is an ordinary ASCII string of
length one (the type of `'x'`), not a separate character type; it widens
implicitly `ascii[1] → ascii` and `ascii[1] → textus`, while `textus[1]`
widens implicitly `textus[1] → textus`.

A sized numeric type uses `signed[W]` or `unsigned[W]` (la `signatus[W]` or `insignatus[W]`), with bare shorthands `i8`/`i16`/`i32`/`i64`/`i128`/`i256`/`i512` and `u8`/`u16`/`u32`/`u64`/`u128`/`u256`/`u512`; non-byte widths pack into row-padded 32-bit tensor words. Other bare markers are `d64`, `inf`, `f16`, `bf16`, `f32`, and `f64`. The three policy words wrap a marker and keep their `<W>` argument:

| Family | Markers | Invalid example |
| ------ | ------- | --------------- |
| `modulus<W>` | `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, and `inf` (the same type as `inf`) | `modulus<f32>` or `modulus<d64>` → a modular word takes an integer width |
| `saturatus<W>` | the same eight integer widths, the float widths `f16`, `bf16`, `f32` and `f64`, and `inf` (the same type as `inf`) | `saturatus<d64>` → a decimal takes only the trapping policy |
| `exactus<W>` | the eight integer widths, `d64`, the float widths `f16`, `bf16`, `f32` and `f64`, and `inf` | none: every width marker is valid; a float cell checks only where a non-finite value is stored or converted into it |

Bare `signatus` / `fractus` remain shorthand for `i64` / `f64`.

Numeric width types expose compile-time members using
`Type.MEMBER`. For signed integer widths and `signatus` (en `signed`), `MIN` is
`-2^(N-1)` and `MAX` is `2^(N-1)-1`. For unsigned integer widths, `MIN` is
zero and `MAX` is `2^N-1`. For `f16`, `bf16`, `f32`, `f64` and `fractus`
(en `float`), `MAX` is the largest finite value, `MIN` the most negative finite
value, `INFINITY` and `NEG_INFINITY` the signed infinities, and `NAN` a
canonical quiet NaN. These members are constants, not float
classification tests. On numeric generic parameters (`signatus I`, `insignatus U`,
`fractus F`; en `signed I`, `unsigned U`, `float F`) the corresponding members
resolve for the concrete type at monomorphization. They are legal in constant
expressions, host code and kernel bodies. Target support may still refuse a
particular representation.

The bare marker (`i32`, `f32`, `d64`, `inf`) is the canonical spelling of a sized
numeric type. The wrapped spelling `signatus<W>` / `fractus<W>` (en `signed<W>` /
`float<W>`, and the same words of every locale pack) is **rejected** at parse
time with `numeric_wrapper_retired` (PARSE040), which names the form written and
the bare replacement. This covers family-correct forms (`signatus<i32>`),
wrong-family forms (`signatus<f32>`, `fractus<i32>`), `signatus<d64>` and
`signatus<inf>`, the removed `signatus<d32>`, extra arguments, and the marker holes
`signatus<_>` / `fractus<_>` (write bare `signatus` / `fractus`, or a bare marker).
`inf` is the one marker with no range: it is integer-only (not a float width),
and an unbounded integer has no word to wrap or clamp at, so `modulus<inf>` and
`saturatus<inf>` are accepted and change nothing.

`d64` is the canonical **decimal** shorthand (`decimal[64, 8]` ≡ `decimal[8]` ≡ `d64`),
and parameterized fixed-point decimals are written `decimalis[W, S]` / `decimalis[S]` (en
`decimal[W, S]` / `decimal[S]`, where `decimal[S]` ≡ `decimal[64, S]`) for money,
accounting, and fixed-precision scaling. A `decimal[W, S]` value is a `W`-bit signed
two's-complement carrier scaled by 10⁻ˢ (`W ∈ 2..=64`, `S ≥ 0`, `10^S ≤ 2^(W-1) - 1`;
for example `decimal[2]` for 64-bit currency at scale 2, or `decimal[32, 2]` for a 32-bit
carrier at scale 2). Bare `decimalis` (en `decimal`) defaults to `d64` on the host, and
is refused in kernels and `<decimal D>` instantiations. A decimal literal in a decimal
context (`d64 a ← 4.2`) keeps its digit text, and `d64` is the scaled integer `i64` × 10⁻⁸: eight
fraction digits and a range of ±92,233,720,368.54775807, so `4.2 + 0.1` is
exactly `4.3`. Arithmetic is exact until the store, the same model as integers:
`+` and `-` are exact, `*` is exact and its scale grows (scale 8 × scale 8 is
exact at scale 16), and `/` rounds half-even to the larger operand scale. A
decimal intermediate has no carrier bound: it stays exact however large it
grows, and no operation traps except division by zero. **Shipped** on
clif-jit, Cranelift, Go, Python, TypeScript and Racket (`sexp`) for `d64` (and
on clif-jit, Cranelift, and the MIR interpreter for arbitrary `decimal[W, S]`;
other executable targets decline custom `decimal[W, S]` by name); Rust, C and
Swift still trap past a 128-bit carrier for `d64`, a defect, and device kernels keep that
bound. The decimal slot applies its policy where the value lands: it
rounds **half-even to scale `S`** and traps when the value leaves the `W`-bit signed carrier range, so
`amount * rate * (1 + tax)` rounds once, at the store; per-step rounding is
written as separate stores. Exact-width raw-bits bitcasts (`decimal[W, S] ↔ bW`,
e.g. `d64 ↔ b64` and `decimal[32, 2] ↔ b32`) are admitted on the signed carrier bits.
Decimals take only the trapping policy
(`saturating<d64>` and `wrapping<d64>` are rejected: a clamped money amount is
silently wrong). The `d` marker is integer-family only: `d64` is not a float
width. Integer literals in a decimal context are rejected
(`decimal_integer_literal_rejected`); write `1.0` or convert explicitly with
`↦`, as for every crossing between number families. A decimal literal with more
than `S` fraction digits into `decimal[W, S]` is a compile error: a written literal is
never silently changed, while a computed value is rounded by the slot. Display: with a `¶` spec the value prints exactly as the spec says (`12.5 ¶
".2"` is `12.50`, rounding half-even when the spec cuts digits); without one
(`print`, `§` holes) it prints the shortest form with trailing zeros dropped,
`12.5` and `12`, never `12.50` or `12.0`. A decimal stores its value only, with
no per-value scale.
`modulus<_>`, `saturatus<_>`, and `instans<_>` are marker holes:
the family stays identity and only the width/precision is inferred from a
same-family witness (exact marker, no lattice widening). Unsolved `_` is an
error, never the bare default. The wrapped holes `signatus<_>` and `fractus<_>`
are retired with the wrapped numeric spelling (`numeric_wrapper_retired`). A
convert hint is never a type argument, so there is no hint hole; hints are
`via` clauses.

### Numeric model

The numeric rules below apply to
scalars on the host; tensors and kernels follow the same store rule
per element, with the device profile of ruling 18.

**Exact values, checked stores.** Integer arithmetic computes the exact
mathematical result; an expression is a number, not a container. For bounded
operands, exact intermediates are subject to the carrier range
[−2⁶³, 2⁶⁴ − 1] (the union of signed and unsigned 64-bit values). The exception
is a chain made only of `+`, `-`, `*`, `⇐`, `∧`, `∨`, `⊻` and `∼` that flows
directly into a `wrapping<W>` slot: the store takes the exact result modulo
2^W, and this chain does not trap at the carrier cap, no matter how large its
exact intermediate becomes. A backend may instead compute each step modulo
2^W, because the final bits are identical. The cap still applies wherever an
intermediate is read exactly — by `print` (including a `§` hole or `¶` format),
comparison, `/`, `%` or `⇒` — and where the result is stored into a
plain/trapping or saturating slot. Outside the wrapping-store exception, an
`inf` operand remains the opt-in way to do exact arithmetic beyond the cap
(see The unbounded integer `inf`). Every store applies its slot's policy:
declaration, assignment, `↑`/`↓`, field, argument, `redde`, `cede`, collection
element, and the other store positions of the spec. `x * 3 / 2` with `x: u8 =
100` computes 150 and fits; with 200 it computes 300, which traps at a plain
store, not at the multiply. A check is omitted only where the compiler proves
the value fits. A value known at compile time is checked at compile time.

**Slot policies.** The policy lives in the type, read once at the declaration:

| Family | Policy at the store | Use |
| ------ | ------------------- | --- |
| bare marker `W` (default) | **traps** if the value does not fit | counts, sizes, money, indices |
| `modulus<W>` (en `wrapping<W>`) | **reduces** modulo 2^W | hashes, checksums |
| `saturatus<W>` (en `saturating<W>`) | **clamps** to W's bounds, once, at the store | pixels, audio, levels |

`saturating<u8>` with `x = 250` and `x + 200 - 100` stores 255, not the 155 that
clamping each step would give; per-step clamping is written as separate stores
into `saturating` slots. This departs from Rust `Saturating<T>` deliberately.
`modulus` reduces only at the store too (operator ruling 2026-10-02: math
happens in the ether): `(a + b) / 2` with `wrapping<u8>` 200 and 100 is
`300 / 2 = 150`, `a + b ≡ 44` is falsum and `print a + b` prints `300`. For
`+ - * ⇐ ∧ ∨ ⊻ ∼` that feed a store directly, reducing once at the end equals
reducing each step, so, for number types, a backend may keep per-operation
modular arithmetic there, where no one can observe the difference (raw bits
`b8`..`b64` are not numbers and act at their width); the operand of `⇒`, `/`, `%`
and a comparison is read, so it is exact. Ported hash and crypto code keeps its
results by storing into a `wrapping<W>` slot before dividing, shifting right or
comparing. A store into a narrower width applies the slot's policy
(`wrapping<u32>` into `wrapping<u8>` reduces). A value read from any cell is a
number; the destination's policy applies to the exact value whatever the source's
policy, without requiring `↦`. A constant stored with `←` follows the slot's policy
(`saturating<u8> w ← 300` is 255, `wrapping<u8> w ← -1` is 255, and a trapping
slot's certain trap is a compile error); a constant in an `=` position
(a `fixum T X = e` constant at module level, in a block or as a `genus` member, field
default, enum member) must fit `W` whatever the policy; a construction field
written with `=` is the same fact. Under ruling 51 a compile-time-known value (a literal,
a named constant or an expression made only of those) is checked
at the store at compile time: a misfit into a trapping cell is a compile error and
a `modulus<W>` or `saturatus<W>` cell applies its policy.
The unbounded integer `inf` is a type (see its subsection below), so a
bounded expression still obeys the 64-bit range above and an `inf` slot never
applies a size policy.

Policies name the representation inside: en `trapping<W>`, `wrapping<W>`,
`saturating<W>`; la `exactus<W>`, `modulus<W>`, `saturatus<W>`. Bare markers
default to trapping for integers and `d64` (e.g. `u8`), IEEE for floats.

Trapping covers integer widths and `d64`; bare markers work in every type
position. Signed `wrapping<i8>` reduces into the signed range: `100 + 100`
stores as −56. Float cells `saturating<F>` and `trapping<F>` (la `saturatus<F>`,
`exactus<F>`) are distinct types over `f16`, `bf16`, `f32` and `f64`. Their
policy applies at the cell, never inside an expression; no operation traps. Bare float follows IEEE:
overflow gives ±infinity, NaN propagates. `saturating<F>` is
`saturating<F, min_finite … max_finite>`: overflow and ±infinity clamp at the
store, NaN traps. `trapping<F>` traps on any non-finite store or conversion.
An `=` initializer must lie in the declared domain, regardless of policy;
out-of-domain constants fail with `E1069`. On `←`, invalid constant trapping
stores and saturating NaN stores fail with `E1069`; saturating clamps remain.
`modulus<F>` (en `wrapping<F>`) is still rejected: a modular word takes an
integer width. The trapping float cell is not available on device targets.

**Ranged store policies.** A store policy takes a range as a
second argument after the width: `saturatus<u32, 0 ‥ 8>` (en
`saturating<u32, 0 ‥ 8>`) stores into `u32` and clamps into `[0, 8)`;
`exactus<i32, -2 ‥ 3>` (en `trapping<i32, -2 ‥ 3>`) traps outside `[-2, 3)`;
`modulus<u32, 0 ‥ 8>` (en `wrapping<u32, 0 ‥ 8>`) reduces modulo the range's
length, offset by its low end, so `10` stored in `wrapping<u32, 0 ‥ 8>` is `2`.
The range is its own type-argument slot (`range_argument`), told apart from a
type or a `size` argument by the range glyph after its first bound. Canonical
formatting pads `‥` and `…` with spaces on both sides in type positions; the
parser continues to accept the earlier tight spelling.

- **The width stays explicit.** The representation, the ABI and the kernel index
  envelope are the width's; the range refines inside it, and a literal range must
  fit it while a run-time size end is intersected with it at the store. Both
  ends are always written (`0 …` alone is `PARSE040 range_bound_required`).
  `‥` is half-open (`0 ‥ 8` holds `0` through `7`) and `…` is inclusive (`0 … 7`).
  `∞` and `-∞` mean no bound on that side (`saturating<i32, -∞ ‥ 8>`); `∞` stays
  illegal as an integer value. `signed` (la `signatus`) is admitted as a range width
  for ranged policy types only (`trapping<signed, 0 ‥ E>`, `wrapping<signed, 0 ‥ E>`,
  `saturating<signed, 0 ‥ E>`), and host `apud` coordinate binders over tensor and
  matrix axes with definite extents are typed as `trapping<signed, 0 ‥ E>`. Unsigned
  widths need a low end of at least 0;
  signed widths take negative ends (`-2 ‥ 3`). A literal range the width cannot
  hold, an empty literal range, or a decimal/`inf` width is refused: `E0727`
  (outside width), `E0726` (empty), `E0729` (unsupported width). Float widths
  admit ranges too, refused when empty or out of width. A named range end may
  take one `+ NATURAL` or `- NATURAL` offset, optionally following
  `size` (`A + 2`, `size B - 1`); arbitrary expressions are not bounds. A named
  end resolves to a static size (`const size N = 8`) at module or block scope, or
  remains a run-time size witness whose stores intersect the range with the width;
  a value name or an unbound size stays `ranged_policy_bound_not_constant`.
- **The policy word is mandatory.** `u8<0 ‥ 8>` is
  `E0730 ranged_policy_word_required`; the edge behaviour is always visible.
- **Each existing form is sugar for one explicit form.** `saturating<u8>` is
  `saturating<u8, 0 … 255>`, a bare `u8` is `trapping<u8, 0 … 255>` and `inf` is
  `trapping<inf, -∞ … ∞>`. A range that is the whole width is the plain form:
  the spellings are one type; no program changes.
- **Arithmetic stays unbounded; the store applies the range.** A value read from
  a ranged cell computes as its width, so `cx + 1` is exact and
  `saturating<u32, 0 ‥ 8>` mixes with any other `saturating<u32, ..>` value in
  arithmetic. Only a store into a ranged cell (declaration, assignment, argument,
  return, field, element, `↑` `↓`) applies the policy once; storing a value of
  another range is a store. A constant stored with `←` follows the policy, and a
  trapping cell's certain trap is a compile error. A value of any integer policy
  stores into a ranged cell and the destination range applies; `↦` is not needed,
  though it stays legal. An empty witness intersection can fail at a store, exactly
  as for the unranged words; `↦` into a `trapping` ranged cell is a checked
  narrowing and is failable.
- **Where it is built.** The MIR runner and the Rust target apply a range;
  the Faber source emitter keeps the authored form (`faber format` prints a
  range half-open); every other target and every kernel refuse the type by name
  (`E0986 ranged_policy_target_unsupported`, `E0684 nucleum_ranged_policy_not_built`).
  On the host, a ranged index proves its access when `0 ‥ E` contains its
  range, and otherwise is refused by name (`E1168 index_range_not_contained`);
  witness ends are compared by identity. Float ranges and kernel facts remain
  later parts of the series.

**List size ranges.** A bracketed length range is the second argument of `lista`:
`lista<signatus, [4 ‥ 8]>` (en `list<signed, [4 ‥ 8]>`) holds four to seven
elements and `lista<signatus, [1 … ∞]>` is never empty (transitional `lista<T, magnitudo lo ‥ hi>` remains accepted and re-emits in `[...]`). The brackets mark a
count bound: a bare range bounds a value (`exactus<u8, 0 … 255>`), and
`lista<T, 4>` or `lista<T, 4 ‥ 8>` is retired by name
(`E0657 list_count_needs_size`). A list range is
trapping only and takes no policy word: `saturatus<lista<T>, …>` and the other
policy words around a list are `E0720 ranged_list_policy_word`. `lista<T>` is
`[0 … ∞]` and `lista<T, [N]>` is `[0 … N]`, one type each. A push past the maximum and a
removal below the minimum report on `⇥`, a `↦` into a range checks the length
and takes `⊥`, and `primus` / `ultimus` of a range with a floor of one return
`T`. Both ends are integer literals or `∞` (`ranged_list_bound_not_constant`),
non-negative (`ranged_list_bound_negative`) and the range holds a length
(`ranged_list_range_empty`); a literal outside it is
`E1238 ranged_list_length_out_of_range`; a target that does not lower it is
`E0985 ranged_list_target_unsupported`.
**Shipped (N7c/N7d):** the
retirement of the long forms: the canonical emitter writes the bare marker and
the parser rejects `signatus<W>`/`fractus<W>` (en `signed<W>`/`float<W>`) with
`numeric_wrapper_retired`; the policy words keep their `<W>`.

**Implicit and explicit failure differ.** A failed implicit store is a trap of
its own identity: it never enters the `⇥` channel, even inside `fac … cape`,
and its message names the value, the destination type and the slot (for an
inferred slot, the expression the type came from). Only an explicit `↦` is
recoverable (`⇥`, `⊥`, `capta`). `⊥` never catches a trap.

**Expression types: the range rule.** The type of a trapping integer
expression is the smallest integer type that holds every possible result,
computed by interval arithmetic from the operands' declared types and never
from the destination. With `u8` operands `a + b` and `a * b` are `u16`, `a - b`,
`-a` and `∼ a` are `i16`, and `a / b`, `a % b`, `a ⇒ n`, `a ∧ b` and `a ∨ b` are
`u8`. Only trapping types grow. A `modulus<W>` or `saturatus<W>`
operand takes part by its declared width and gives the same range-rule type: the
word reduces or clamps only where a value is stored into a slot, never
mid-expression (number types only: raw bits `b8`..`b64` act at their width).
Growth stops at the 64-bit containers: past them the
type keeps the sign of the range (`i64` if it can be negative, else `u64`), so
`u64 - u64` is `i64` (operator ruling 2026-09-30: it does not become `inf`;
write `a ↦ inf - b` for the exact difference). `_` slots take the expression's
type (`fixum _ t ← a + b` with `u8` operands is `u16`); a collection literal
with no declared element type, conditionals and `summa` follow
the same rule. The one exception to the growth cap is an operand typed `inf`:
see The unbounded integer `inf`.

**Untyped constants.** A literal, or an expression made only of literals, is
an exact number with no type. Beside a typed operand its value joins that
operand's range; in an annotated slot it takes the slot's type and must fit at
compile time (`fixum u8 d ← 10 - 100` is a compile error); otherwise it
defaults to `signed`. A constant of any length is an
exact number: an integer literal has no upper bound (see The unbounded integer
`inf`), and where it may land is decided by the slot. Beside a float operand it is checked once: an integer
constant must be exactly representable (`x + 1` with `x: f64` is legal, 2⁵³ + 1
is a compile error), a constant beyond the float's finite range is a compile
error, and a decimal literal rounds to the nearest float.

**Implicit widening is lossless only.** Integer widenings that hold every value
stay implicit (`u8 → i16`); `u64` has no bounded target and requires `↦`, and
its one implicit target is `inf` (every integer width widens into `inf`, which
widens into nothing). Crossing number
families (integer, `d64`, float) always needs `↦`, in arithmetic and at stores:
`fixum fractus f ← n` with `n: i32` needs `n ↦ f64`. Binary floats, including ranged cells, store across policies implicitly at the same width or by lossless widening; the destination policy applies. `u64` with a typed signed
operand is a compile error in every join (arithmetic, value conditional branches, `∧ ∨ ⊻`,
collection literals, `summa`): `u64_signed_arithmetic_requires_conversion`,
fixed with `↦` (to `i64` or to `inf`). Untyped constants are exempt (`x - 1` with `x: u64` is fine).
Kernels widen integers the same way, and refuse an implicit join that would yield
`f64` (write `x ↦ f64`).

**Division.** `/` is the programmer's division and `÷` the mathematician's. On
integers `a / b` is ⌊a / b⌋ and `a % b` is `a − b·⌊a / b⌋`, which takes the
**divisor's** sign: `7 / 2` is 3, `-7 / 2` is −4, `-7 % 2` is 1, `7 % -2` is
−1. The only failure is a zero divisor. Floor is the mathematical division
(`x % 2 ≡ 1` holds for every odd `x`, and `/` agrees with `⇒`); code ported from
C, Java, Rust or Go changes its results on negative operands. `/` on floats is
IEEE division. An operation's type is fixed by its operands, never by the
destination: `fixum fractus avg ← a / b` with integer operands is a compile
error (`integer_quotient_to_float_requires_true_division`) whose help points at
`÷`.

`a ÷ b` is real division and never yields an integer, including between
constants. On floats and `d64` it equals `/`. On integers the result is the
smallest float that represents every value of both operand types exactly,
never below `f32`:

| Widest integer operand | `÷` result |
| ---------------------- | ---------- |
| `i8`, `u8`, `i16`, `u16` | `f32` |
| `i32`, `u32`, `i64`, `u64`, default `signed` | `f64` |

Mixed widths use the wider operand (`i8 ÷ i32` is `f64`). Operand types are the
range-rule types (`(a + b) ÷ c` with `u8` operands keys on `u16`); an untyped
constant joins by value (`u8 ÷ 2` is `f32`) or defaults to `signed` alone (`7 ÷ 2`
is `f64`, 3.5). `f16` is never chosen implicitly. `÷` has `/`'s precedence and
associativity and the same glyph in every locale. It is not exact: `1 ÷ 3`
rounds, and `i64`/`u64` values above 2⁵³ round even in `f64`. An integer zero
divisor traps; float operands keep IEEE (`x ÷ 0.0` is ∞). It has no method
twin. The same result type applies per element on tensors.

**Bit operations and shifts are pure math.** `∧ ∨ ⊻ ∼` and unary `-` compute the
exact value on infinite two's-complement integers, so `∼ x` is `-x - 1` (`∼ 250`
is −251, which traps when stored into an unsigned slot; `flags ∧ ∼ mask` still
works). Fixed-width complement is what `wrapping<W>` is for (`∼ x` on
`wrapping<u8>` 250, stored into a `wrapping<u8>` slot, is 5). `x ⇐ n` is `x * 2ⁿ` and `x ⇒ n` is `⌊x / 2ⁿ⌋`. The
count is not masked to a receiver width: `x ⇒ n` past the value's size is 0 (or
−1 for a negative `x`) and never traps, `x ⇐ n` traps only past the 64-bit
range (never on an `inf` operand), on `wrapping<W>` it wraps at the store, and a
negative count is an error (a compile error for a constant). The count may be
any integer type.

**Comparisons are exact across families.** `≺ ≻ ≼ ≽ ≅ ≇` accept operands from
different number families with no `↦` and compare the true mathematical values
(`i64 ≺ f64` is exact even above 2⁵³; NaN compares false). `≈`/`≉` compute in
the float operand's width. `≡`/`≢` are structural and exact-type except for integer values, so
`1 ≡ 1.0` is rejected. For same-typed classes (`genus`) and unions
(`discretio`), structural equality compares every field recursively; union
values must also have the same variant. The rule requires every field and
payload to support `≡`, and a non-comparable field is refused with a diagnostic
naming it (refusal is partial). Between integers of any width and policy `≡`/`≢` compare by exact value, as `≺` does;
across number families they are unchanged. A comparison stores nothing, so the family-crossing rule
does not reach it.

**Whole-aggregate square comparisons.** The universal all-element square comparison
glyphs `⊏` (`U+228F`), `⊑` (`U+2291`), `⊐` (`U+2290`), and `⊒` (`U+2292`) sit at the
comparison tier alongside `≺ ≻ ≼ ≽ ∈ ∉` and are backed 1-for-1 by the zero-underscore
methods `below`, `beloweq`, `above`, and `aboveeq` on numeric `tensor`, `vector`, and
`matrix`. Each tests whether every coordinate satisfies `<`, `<=`, `>`, or `>=`
(universal all-strict quantification, not Pareto product order) and returns a single
scalar `bool` through a fused boolean reduction without allocating an intermediate
mask buffer. In particular, tied coordinates and empty shapes follow universal
quantification rather than strict partial-order laws: for `a = [1, 2]` and `b = [1, 3]`,
`a ⊑ b` is `true` and `a ≢ b`, yet `a ⊏ b` is `false` (coordinate 0 ties); for any
empty shape `[0]`, all four operators—including `empty ⊏ empty`—evaluate vacuously to
`true`. Operands are either two equal-shape aggregates from the same family with
matching numeric element type, or one numeric shaped aggregate and a matching scalar
(both broadcast directions for glyphs; same-shape or scalar argument for methods). Any
floating-point `NaN` yields `false`.
Non-shaped operands (sets, ranges, lists, strings, scalar pairs), cross-family
pairs, non-numeric elements, shape mismatches, and element-type mismatches are
rejected with structured diagnostics.

**Conversion.** `↦` is the checked, recoverable form (`∷` states only
what the compiler can prove, and `↦` is a check). Into a trapping integer type
it is a magnitude-checked narrowing that fails through `⇥`, `⊥` or `capta`. Into
a `wrapping<W>` type it reduces the exact source value modulo 2^W, and into a
`saturating<W>` type it clamps it; neither can fail and neither takes a `⊥`
(integer and `d64` sources). `fractus ↦` an integer width `W` saturates at the target
width, NaN converting to `0` (the cross-tier Rust `as` status quo); integer
`W` arithmetic traps on overflow while float→integer conversion
clamps. Overflow policy lives in the type. For number types there are no per-operation
checked, wrapping, or saturating method families (raw bits `b8`..`b64` act at
their width). To ask "does this fit?" of untrusted
input, convert it to the narrow type with `↦` and handle the failure through the
error channel. The `inf` rows are in The unbounded integer `inf`.

**AIR.** AIR (`@ radix lane "air"`) has no representation for a trap, so in an
AIR-lane function an integer store is admitted only when the range rule proves
it fits, and an operation whose exact intermediate could leave the 64-bit range
is rejected the same way. A store that would need a runtime check is a compile
error naming the store; declare a wider slot, or write `↦` with a `⊥` default.
There is no exemption. An `inf` type is rejected in an AIR-lane function
outright (`air_unbounded_integer`): AIR has no representation for a heap value.

**The unbounded integer `inf`.** `inf` is the opt-in integer with no range: every integer is a
value, ∞ and NaN are not (`inf` has no upper bound; ∞ is not one of its
values). It is never a default and is never inferred from bounded operands; an
author writes `inf` in a slot or converts with `↦ inf`. Its rules in full:

- **Spelling.** `inf` is a width marker in the `signatus` family, written the
  same in every locale: it is not a keyword and has no glossary word, and, like
  `u8`, it is reserved in type position only. `inf`, `trapping<inf>`,
  `wrapping<inf>` and `saturating<inf>` (la `exactus<inf>`, `modulus<inf>`,
  `saturatus<inf>`) are one type; the policy words are accepted and never
  produce a wrapping or saturating word. `faber format` keeps the author's
  spelling among them. `∞` remains the IEEE float literal and is never an `inf`
  value (`fixum inf x ← ∞` is a compile error); a float ∞ prints as `inf`, the
  same three letters, by the long-standing float print rule.
- **Literals.** An integer literal may have any number of digits in decimal,
  `0x`, `0o` and `0b` forms. A literal, or an expression made only of literals,
  is an exact untyped constant whatever its size, folded exactly. It lands
  where its exact value fits: in an `inf` slot, or beside an `inf` operand,
  always; in a bounded slot, beside a bounded operand, or as the default `signed`,
  only if it fits that range, else `numerus_literal_out_of_range` (so
  `fixum _ x ← 18446744073709551616` is a compile error and
  `fixum inf x ← 18446744073709551616` is legal). A `casu` constant pattern on
  an `inf` subject takes a big literal. A position that names a size or a
  code rather than a value (capacity, tensor extent, `exitus` code, `proba`
  count, enum member value) keeps the `u64` range: a longer literal there is a
  parse error.
- **Join.** An operand typed `inf` makes the result `inf` for every integer
  operator (`+ - * / % ⇐ ⇒ ∧ ∨ ⊻`, unary `-` `∼` `√ ∛ ∜`, `power`, `summa`, value conditional
  branches, collection literals). An untyped constant beside an `inf` operand
  joins by exact value. Nothing else changes: bounded operands keep the 64-bit
  cap, and `u64 - u64` stays `i64` (it does not become `inf`).
- **Widening.** Every integer width, `u64` included, widens implicitly into
  `inf` (`fixum inf x ← u` needs no `↦`); `inf` widens into nothing. Crossing
  families (float, `d64`) still needs `↦`.
- **Arithmetic.** Exact and never a size trap: `+ - *` do not trap; `/` is
  floor and `%` the floor remainder; `∧ ∨ ⊻ ∼` act on infinite two's
  complement; `x ⇐ n` is `x · 2ⁿ` and `x ⇒ n` is `⌊x / 2ⁿ⌋` with no cap;
  `power` is exact; `÷` is true division in `f64`. The only failures are a
  zero divisor, a negative shift count or exponent (the existing traps), and
  exhaustion of memory, which is a resource fault: fatal, never the `⇥` channel,
  never caught by `cape`. The language sets no upper bound; an implementation
  may (the MIR runner has a configurable bit-length ceiling).
- **Comparison and keys.** `≺ ≻ ≼ ≽ ≅ ≇` compare exact mathematical values
  against any integer width, `d64` or float (±∞ order beyond every integer);
  `≡ ≢` compare integer values exactly across widths and policies, including `inf ≡ i64`. An `inf` value is hashable
  and totally ordered, so it is a valid `tabula` key and `copia` element.
- **Stores.** A store into an `inf` slot is total and emits no check. A store
  from an `inf` value into a bounded trapping slot is an implicit checked
  narrowing: it traps (`implicit_store_out_of_range`, never `⇥`), unless a
  constant is proven to fit. A `wrapping<W>` or `saturating<W>` slot reduces or
  clamps an `inf` value without requiring `↦`; `↦` stays legal.
  `saturating<u64> hi; hi ↑` at the bound still
  traps; the clamp is written `((hi ↦ inf) + 1) ↦ saturating<u64>`.
- **Conversion `↦`.** Any bounded integer, including a word, converts to `inf`
  and never fails. `inf ↦` a trapping width is a magnitude-checked narrowing and
  is failable (a handler is required except for a proven constant); into
  `wrapping<W>` / `saturating<W>` it reduces / clamps and cannot fail. `inf ↦`
  a float rounds to nearest-even and yields ±∞ beyond the float's finite range
  (a constant beyond it is a compile error); a float or `d64` `↦ inf` needs a
  rounding choice, `via floor|ceil|half_even|trunc` (toward −∞, toward +∞,
  nearest with ties to the even neighbour, toward zero); the bare conversion is
  `E1367 float_to_integer_requires_rounding`. The conversion is failable and
  reports on the error channel for NaN and ±∞ (a handler or `⊥ default` applies,
  as for other failable numeric conversions). `inf ↦ d64` is range-checked and
  failable. `textus`/`ascii ↦ inf` accepts an
  optional sign and digits of any length (failable on malformed input; `via
  hex|bin|oct` as for other integers); `inf ↦ textus` writes the decimal digits.
  `inf ↔ lista<b8> via be|le` is the minimal two's-complement encoding and its
  exact inverse. `inf ↦ bN` is rejected (no fixed width), and
  `inf ↦ textus[1] via code` is not a row (write `x ↦ u32 ↦ textus[1] via code`).
  `inf ↔ valor`/`json` carries the integer exactly.
- **Host only.** `inf` has no device layout. `tensor`, `sparsa`, `vector` and
  `matrix` reject an `inf` element (`tensor_element_unbounded`; use
  `lista<inf>`), a kernel rejects an `inf` parameter, return, local or field
  (`nucleum_host_type`), and an AIR-lane function rejects every `inf` type
  (`air_unbounded_integer`).
- **Collections and loops.** `lista<inf>`, `tabula<inf, V>`, `copia<inf>`,
  tuples, `inf ∪ nihil`, genus fields, variant payloads and generic
  instantiation at `inf` are ordinary. In `itera ab a ‥ b` the binder takes the
  join of the bounds (an `inf` bound gives an `inf` binder).
- **Display.** `print`, a `§` hole in a template and a composite print show the
  decimal digits with a leading `-` for a negative, with no grouping or suffix;
  the `¶` integer specs apply as for `signed`.

**What is shipped.** `inf` is shipped; every rule above is checked at compile
time and computed exactly at run time. The front end accepts the type in all
four spellings, the host-only rejections, big literals and their slot rule, the
join, widening, store and conversion typing rules, and comparisons. Literal-only
float expressions fold exactly before the slot rounds them. Run-time
semantics are carried per target, on an unbounded integer of the target's own:

- **Supported.** The MIR runner (the oracle), Rust, TypeScript, Go and Python
  run the arithmetic, comparison, conversion and display rules above; the
  runner also runs the `itera` binder over `inf` bounds. The runner, Rust and TypeScript also carry
  the `lista<b8> via be|le` and `valor`/`json` rows with every digit; Go carries
  `valor ↦ inf` and `lista<b8> via be|le`. The Racket (`sexp`) target carries the
  arithmetic and comparison rows.
- **Named gaps.** Python has no `↦ valor` and no `lista<b8>` route; the Racket
  target lacks formatted display, genus printing and `↦ valor` (as it does for
  every type); Go fails closed on a few container and intrinsic constructs
  holding an `inf`. Swift uses `FaberRuntime.Magnus` for arithmetic, comparison,
  conversion, text, byte, `valor`, display, list-index and `itera` range rows;
  other forms produce a named `inf_target_unsupported` diagnostic.
  TypeScript uses `number` through ±(2⁵³−1), then promotes
  `signed`, `i64`/`u64`, and 64-bit modular or saturating integer cells to exact
  `bigint` values; narrower integer widths remain `number`. Values are
  normalized to `number` at number-only JavaScript APIs, and integer/float
  comparisons retain exact ordering. Each remaining gap is a named compile-time
  diagnostic or a documented trap, never a bounded substitute.
- **Fail closed.** LLVM and Wasm have no unbounded carrier and reject `inf`
  with a named diagnostic (`llvm_target_inf_unsupported`,
  `mir_wasm_unsupported`). The language does not change to fit them. Metal,
  WGSL and AIR never carry `inf`: it is host only, rejected by language rule
  before emission.

The per-target rows with their open gaps are kept in the target capability
matrix and the numeric model; this file states only the language.

### Generic Collections

| Faber          | Meaning  |
| -------------- | -------- |
| `lista<T>`     | array    |
| `lista<T, [N]>`  | shipped bounded array (en `list<T, [N]>`); capacity uses `[N]` (or `[lo … hi]` / `[lo ‥ hi]` for length ranges, `[_]` to infer capacity); transitional `lista<T, magnitudo N>` remains accepted; bare `lista<T, N>` is `E0657 list_count_needs_size`. |
| `queue<T>`     | shipped; unbounded FIFO queue |
| `queue<T, [N]>`  | shipped bounded FIFO queue; capacity uses `[N]` (`[_]` infers capacity); transitional `queue<T, magnitudo N>` remains accepted. |
| `stack<T>`     | shipped; unbounded LIFO stack |
| `stack<T, [N]>`  | shipped bounded LIFO stack; capacity uses `[N]` (`[_]` infers capacity); transitional `stack<T, magnitudo N>` remains accepted. |
| `tabula<K,V>`  | map      |
| `tabulae<K,V>` | ledger: a map that keeps its entries in insertion order (en `ledger`); `tabula` and `tabulae` sit one letter apart on purpose, "two shades of the same thing" (Roman account books were `tabulae`). Parses and type-checks in every type slot a map is accepted; every operation on a ledger value is refused (`ledger_operation_not_implemented`) until the operations land. |
| `copia<T>`     | set      |
| `fiet<T>` | async  |
| `fiunt<T>`    | generator |
| `flumen<T>` | stream |
| `tensor<T, Figura>` | dense homogeneous buffer whose shape `Figura` is part of the type: element type and rank are static; each extent is a compile-time size or an explicitly lifted run-time size (`size n`), checked at its store; numeric methods require numeric element types |
| `vector<T, [N]>` | register-class numeric vector with static width `N` (single dimension, not buffer-backed). Canonical spelling uses `[N]` (matching `vf32[4]`, `tensor<T, [...]>`, and `matrix<T, [R, C]>`); `vector<T, [_]>` is the width hole. Transitional `vector<T, magnitudo N>` / `vector<T, magnitudo _>` remains accepted and re-emits as `[N]` / `[_]`; bare `vector<T, 4>` is `E0783 vector_width_needs_size`, and bare `_` is `E0593 capacity_hole_requires_size`. |
| `matrix<T, [R, C]>` | register-class numeric matrix with exactly two static dimensions (not buffer-backed and not a tensor alias) |
| `atomic<T>` | storage-sensitive atomic cell; v1 accepts `i32` / `u32` elements only and access must go through atomic methods |
| `sparsa<T, Figura>` | sparse homogeneous buffer whose shape `Figura` is part of the type (element type, rank, and extents are compile-time); omitted coordinates equal zero; numeric methods require numeric element types |
| `trapped<R, T>` | built-in discriminated union of a `capta` capture boundary: `returned` carries `value: R`, the block's trailing expression, and `thrown` carries `error: T`, the error type or union of error types that can escape; `R` and `T` are separate slots, so a `string` success with a `string` error is legal; read it with an ordinary `discerne` (en `match`) |
| `erratum<T>` | en `error<T>`; the compiler-owned error carrier: one field `payload: T` and nothing else (no message, origin or cause). It is what `⇥ T` means underneath and what `cape` binds around; a nested `⇥ erratum<T>` is mechanical expansion. Reader spellings come from the locale packs (`error` in en, `erratum` in la). |

For square 2×2, 3×3 and 4×4 matrices of `f32` or `f64`, `m.det()` (la `m.determinans()`) returns the determinant as a non-optional element scalar. It uses the full matrix with no epsilon or clamping; singular matrices produce zero. Other element types or shapes are rejected with `E1954`.

`size` is an exact natural value type (including zero); `signed` may be negative. Lift an `signed` at its checked store: `let size N ← n` (la `sit magnitudo N ← n`) captures a write-once run-time size witness for tensor extents and literals. It requires an initializer; `mut size`, `ref size`, and deferred `let size N` are not witnesses. A static size is `const size N = 64` (la `fixum magnitudo N = 64`), with a natural literal. The retired `const size N ← n` reports `PARSE010 runtime_const_retired`, with `let size` as replacement. The store checks `n ≥ 0` once; failure is a recoverable error. Signatures cannot bind `signed` parameters remotely, and a bare value name is never a lift. A size value widens to read-only `signed` (`print N`, `N + 1`).

A `figura` is `_`, a natural number, a size identifier, or a bracketed list of nested figura values; empty `[]` is rank-0. Dimension arithmetic admits addition or subtraction of natural constants and division by positive natural constants: `[N-1]`, `[D/2]`, and `[(D-2)/3]`. Division binds more tightly than addition or subtraction. Size division is exact, so a negative extent, zero divisor, or nonintegral result is invalid; it does not use ordinary integer floor division. Bare `tensor<T>` is incomplete — use `tensor<T, []>` for rank-0 or `tensor<T, _>` to infer shape.

Shape lists can contain `_`, as in `row.expanded([_, 64])`. These holes are valid only in tensor shape arguments. A shape witness or expected tensor type supplies their extents; they are not scalar placeholders.

`a.dot4(b)` sign- or zero-extends each lane before multiplying, then sums into `i32`. Both vectors must have four `i8` or `u8` lanes (mixed signedness is allowed); otherwise `E1836`.

`w.scaled(scales[, biases])` is a lazy `tensor<S, [N, K]>` view fused into `⋅` (`E1893`–`E1905`).

`bank.routed(ids, gates, x)` contracts `bank: [E, Out, In]` with `ids` and `gates: [T, K]` and `x: [T, In]`, producing `[T, Out]`. Each slot contributes `gates[t,k] * (bank[ids[t,k]] ⋅ x[t])`, including repeated ids. All extents are positive; ids are i32 or u32 and must be in range, including when a gate is zero. Bank, gates and input share f32 or f64 elements. Incompatible operands are `E1957`. Routing buffers remain device-resident on the device path. Reverse differentiation is not yet implemented.

`vacua` is the default empty instance of the declared type on the left, whatever that type is. A list, map, or set gets the empty collection. A dense `tensor<T, Figura>`, `vector<T, [N]>`, or `matrix<T, [R, C]>` gets its zero, so `tf32[2, 3] blank ← vacua` means exactly `tf32[2, 3] blank ← tf32[2, 3] {}`: the shape is the declared shape and every element is zero. That holds wherever the type is known (a declaration, an assignment target, a parameter, a return). Every extent must be resolved, as for the typed zero: a `_` extent, a non-literal vector width or matrix extent, or an affine extent (`[N+1]`) leaves nothing to build and is refused with `E1302 vacua_requires_resolved_extents`. `vacua` for `tensor<T, []>` produces a rank-0 tensor (one default-initialized element slot, its zero). `vacua` for `sparsa<T, Figura>` (any shape) produces an all-zero sparse tensor with no stored entries.
`matrix<T, Figura>` requires exactly two dimensions; bare `matrix<T>` and one- or three-axis matrix shapes are rejected.
`atomic<T>` requires `T` to be `i32` or `u32` in v1. Atomic cells are not interchangeable with their element type; use `load`, `store`, `exchange`, and `compare_exchange` receiver methods.
Construct multi-dimensional tensors via `structa` / `↦`, or build the typed zero with `Type {}` (below).

**The typed zero `Type {}`.** The zero of a type is written as the type followed by empty braces; it is the `typed_constructor` rule (`Genus { field ← value }`) applied to every type: `{}` means build a value and override nothing, so every part takes its default. It is legal for `tensor<T, Figura>`, `vector<T, [N]>`, `matrix<T, [R, C]>` and their prefixed sugar (`tf32[2, 3] {}`, `vf32[4] {}`, `mf32[2, 2] {}`), including a tensor whose element is a vector (`tensor<vector<f32, [4]>, [H, W]> {}`) and extents that are size parameters; a vector width and a matrix extent must be literals (`constructor_register_extent_requires_literal`). It is a value expression, so it can be a receiver (`tf32[4] {}.reple(1.5)`). Where the type is already declared, `vacua` is sugar for it: `T x ← vacua` and `T x ← T {}` are the same value for a tensor, vector, or matrix `T`. The bare type as a value (`← tf32[2, 3]`) is retired and refused with `PARSE030 constructor_requires_empty_braces`; `Type []` is refused by the same diagnostic; `lista<…> {}` is refused by name (`constructor_type_not_claimed`); a call-form constructor is refused (`constructor_store_position_only`). The stated bracket constructor `lista<T>[1, 2]` builds a list whose element type is `T` and may leave a type-argument slot as a hole its elements solve (`lista<_>[1, 2]` infers the element, `iuncta<_, string>[1, "x"]` the first tuple slot); a slot the elements cannot solve is a named error (`cannot_infer_empty_list_element_type` for `lista<_>[]`, `expression_type_mismatch` for `iuncta<_, string>[1, 2]`). Like every constructor it is a store-position form, so `f(lista<signed>[1, 2])` is `constructor_store_position_only` and the value must be bound to a name first, while `lista<…> {}` stays refused by name. A bracket literal is the same constructor with the type left out: the bare `[1, 2]` is a hole with a default, so in a typed cell it takes the cell's bracket type — `const lista<signed> xs ← [1, 2]`, `const copia<signed> s ← [1, 2]` (en `set<signed>`) and `const iuncta<signed, signed> t ← [1, 2]` build the list, the set and the tuple the cell declares; a set collapses its duplicates, and `_ [1, 2]` is the hole with no default that must be solved from context (`const copia<signed> s ← _ [1, 2]`). There is no fill form: data enters a typed value by conversion (`↦`), never by the constructor. **The inferred constructor `_ { … }`.** With the hole type `_` before the braces the constructor builds the expected type, so the type is not written; it takes fields (`_ { name ← value }`), entries (`_ { "key": value }`, the `json_literal` members) or the empty `{}`, and without an expected type it is `E1371 inferred_constructor_no_expected_type`. The braces alone carry the same meaning: `{ field ← value }` leaves the type slot out, which implies the hole, and the cell supplies the type; the bare form claims as a constructor when its head member is a field initializer (`←`, `↤`, or the temporarily accepted legacy `=`), while `{"key": value}` stays a JSON literal. An empty `{}` or `[]` has no contents to borrow a default from and needs a typed cell (`const copia<signed> s ← []`, `const lista<signed> xs ← []`, `const json j ← {}`); with no typed cell it is `E1371 inferred_constructor_no_expected_type`, and `vacua` (en `empty`) is the contents-free spelling of the same empty value wherever the type is declared. A stated type before a keyed literal builds that type (`json { … }`, `map<K, V> { … }`), a bare keyed literal needs a typed cell. `*` is the field-list hole, legal only as the sole argument of `record<...>` (la `ratio<...>`): `record<*>` is the whole field list, solved from the shape, `record<g: f32, *>` is `ratio_field_list_hole_not_sole`, and `record<_>` stays `ratio_type_arg_label_required`; a bare `{ field ← value }` with no typed cell is `record<*>` (a record), while `_ { … }` has no default.
`Type(...)` is not a construction form: `vector<f32, [4]>(...)`, `matrix<f32, [2, 2]>(...)`, `tensor<f32, [2, 2]>(...)`, and scalar forms such as `signatus("42")` are rejected. Use `value ↦ Type`, named library constructors, or `Genus { field ← value }` records.

Tensor index/shape intrinsic slots (`accipe`, `ponde`, `reshape`, `crea`, `structa`) accept integer lists that fit the canonical `lista<signatus>` / `&[i64]` runtime boundary at call sites (e.g. `lista<u32>` for GPU thread ids; not `lista<u64>`). This is a structural exception scoped to those slots — it does not widen the signed↔unsigned numeric lattice (see Index vector parameter policy in `tensor-intrinsics.md`).

A tensor's `formata<tf32[1, D]>()` (en `view`) takes a tensor type, also writable as `formata<tensor<f32, [1, D]>>()`, and preserves its element type and count. For symbolic axes, the host checker currently accepts identical nonzero normalized products of literals and size parameters with an `i64`-representable literal coefficient, such as `[D]` and `[1, D]`; it folds literals, drops factors of one, and compares parameter factors regardless of order. A dominating product-equality fact over immutable size parameters also proves a split count: `adfirma H * DH ≡ QD` (en `assert`) lets a `tf32[H, DH]` receiver reshape to `tf32[QD]`, and a `si` guard proves the same way — `si H * DH ≡ QD` on its taken edge, `si H * DH ≢ QD` on the untaken (`secus`) edge. The fact equates exactly the two written size-parameter products: a literal factor, a computed operand, or an equality naming other parameters proves nothing, and the fact ends with its assertion frame or branch, so outside that block the count is unproven. An unproven symbolic count is `E1274 tensor_formata_unproven_symbolic_reshape`. The receiver form `formata<_>()` takes its target tensor type from the expected type; without an expected tensor type it reports `E1273 tensor_formata_hole_requires_expected_type`. The Rust emitter still refuses symbolic targets.

Value unions use inline `T ∪ U` (nullable: `T ∪ nihil`). The standalone `∪` hole infers a multi-member union; `_` infers a single inhabitant. Tagged unions use `discretio`.
`copia.unio()` is a set method, not a type constructor.

### Type Sugar

The bare width marker (`u32`, `f32`, `d64`, `inf`) is the canonical spelling of a
sized numeric type, and `lista<u32>` is the canonical collection form. The wrapped
`signatus<W>` / `fractus<W>` form is rejected (`numeric_wrapper_retired`). Type
sugar (`lu32`, `tf32`, …) is an ergonomic alternate spelling for collection
types. It is **type-position only** and **semantically identical** to the long
form — the compiler treats both the same. This is the single canonical
reference for sugar; the rest of the specification uses the long collection form.

Sugar combines a width marker with an optional one-letter family prefix. Width
markers are `i8`/`i16`/`i32`/`i64` (signed), `u8`/`u16`/`u32`/`u64` (unsigned),
and `f16`/`f32`/`f64` (float); `inf` (the unbounded integer) is a bare marker
only. A bare width marker (no prefix) sugars the scalar
numeric type; a family prefix sugars a collection of that width. In the grammar,
`WIDTH_MARKER` is a bare marker; `LISTA_WIDTH_SUGAR`, `TENSOR_WIDTH_SUGAR`,
`SPARSA_WIDTH_SUGAR`, `VECTOR_WIDTH_SUGAR`, and `MATRIX_WIDTH_SUGAR` are that
marker prefixed with `l`, `t`, `s`, `v`, and `m`, respectively. The list prefix
alone also accepts the raw-bits widths `b8`, `b16`, `b32`, and `b64`:
`lb8`, `lb16`, `lb32`, and `lb64` denote lists of those types. The bare
`bN` types and their nonnumeric domain rules are unchanged.

| Sugar | Long form | Bracket rule |
| ----- | --------- | ------------ |
| `i8` … `u64`, `f16`/`f32`/`f64`, `d64`, `inf` | none: the bare marker is the type (the wrapped `signatus<W>` / `fractus<W>` long form is rejected, `numeric_wrapper_retired`) | none (bare marker) |
| `cf32`, `cf64` | `complexus<f32>`, `complexus<f64>` (en `complex<f32>`, `complex<f64>`) | none |
| `lf32`, `lu32`, `li64`, … | `lista<f32>`, `lista<u32>`, `lista<i64>`, … | none |
| `lb8`, `lb16`, `lb32`, `lb64` | `lista<b8>`, `lista<b16>`, `lista<b32>`, `lista<b64>` | none |
| `tf32`, `tf32[2, 3]`, `ti64[N]` | `tensor<f32, _>`, `tensor<f32, [2, 3]>`, `tensor<i64, [N]>` | optional `Figura` |
| `sf32`, `sf32[2, 3]`, `si64[N]` | `sparsa<f32, _>`, `sparsa<f32, [2, 3]>`, `sparsa<i64, [N]>` | optional `Figura` |
| `vf32`, `vf32[4]`, `vu32[3]` | `vector<f32, [_]>`, `vector<f32, [4]>`, `vector<u32, [3]>` | optional single width |
| `mf32[4, 4]`, `mf16[2, 2]`, `mu32[3, 3]` | `matrix<f32, [4, 4]>`, `matrix<f16, [2, 2]>`, `matrix<u32, [3, 3]>` | **required**, two dimensions |

Bracket shapes: `[]` is rank-0, `[2, 3]` is a fixed shape, and no bracket infers
the shape (`_`). Matrix requires exactly two dimensions. Sugar never uses `<>`.
For non-width element types (e.g. `tensor<textus, [3]>`), use the full form.

Sugar applies in type syntax only — value names (`tf32`, `lf32`, `lb8`, …) are unchanged. Bits widths take only `l` (`tb8`, `sb8`, `vb8`, `mb8` stay unknown). `inf` takes no prefix (`linf`, `tinf`, `sinf`, `vinf`, `minf` stay identifiers; collections may not hold `inf`).

Parameterized integers (`signatus[W]` / `insignatus[W]`, en `signed[W]` / `unsigned[W]`) take static size widths `2..=65535` (signed) or `1..=65535` (unsigned), including size expressions/generics; symbolic widening is allowed within the same family (`target ≥ source`) or unsigned→signed (`target > source`). `i8`/`u8`…`i512`/`u512` alias power-of-two widths. Bare `signed`/`unsigned` default to `i64`/`u64` on host, and bare or symbolic widths are refused in kernels (bare also for `<signed I>`/`<unsigned U>`).

Concrete single-word integers (`signed[2..=64]`, `unsigned[1..=64]`, `i8`–`i64`, `u8`–`u64`) and raw bits (`bits[1..=64]`, `b8`–`b64`, `words[N]`/`verba[N]` ≤ 64 bits) expose seven pure `W`-bit pattern methods: `.clz()`, `.ctz()`, `.ones()` (returning `unsigned[W]` or `bits[W]`; zero gives `W`/`W`/`0`), `.rotl(k)`, `.rotr(k)` (integer `k`, mod `W`, `E1951` on static negative, runtime fault on dynamic negative), `.bswap()` (`W % 8 == 0`, `E1949`), and `.reverse()` (la `inverte`, pure unlike mutating list `.reverse()`). Bare `signed`/`signed`/`unsigned`/`inf` fail `E1947`; `W > 64` or symbolic widths fail `E1948`.

Parameterized decimals (`decimalis[W, S]` / `decimalis[S]`, en `decimal[W, S]` / `decimal[S]` ≡ `decimal[64, S]`) require `W ∈ 2..=64`, `S ≥ 0`, `10^S ≤ 2^(W - 1) - 1`; `d64` aliases `decimal[64, 8]`. Bare `decimal` defaults to `d64` on host; bare and symbolic decimals are refused in kernels (bare also for `<decimal D>`).

`modulus<W>`, `saturatus<W>`, `exactus<W>` have no sugar (write `modulus<u32>`, etc.; bare `u8` is trapping).

**Spelling preference (non-normative):** prefer long collection forms (`lista<u32>`) in general code, sugar in numeric/tensor code.

---

## Control Flow

### Conditionals

- `si a { … } sin b { … } secus { … }` is statement-only; neither `sin si` nor `secus si` parses.
- `ubi c ergo a secus b` (en `when c then a else b`) narrows like `si`. A scalar condition evaluates only the selected arm.
- Group it as a tighter operand (`E1864`): `k * (ubi c ergo a secus b)`. It fits full expressions, including either side of `⇇`.
- `ubi(x)` can be a call. In an ambiguous `si`/`sin` head the call wins only if the whole statement parses.
- Nesting in the condition or either arm is `E0382` (`conditional_nested`), even grouped or with mixed spellings.
- The formatter emits prefix syntax even from legacy `c ✓ a ✗ b`. `?:` and `sic`/`yields` are retired with migration hints; `✔` and `✘` get glyph hints.
- `ergo` takes one statement; `∴ e` means `ergo redde e`. `tacet` is a no-op.

### Loops


- `dum` = `while`, the `itera` head continuation guard
- `itera` heads are comma-separated clauses: each comma opens the next loop inward, outermost first, and binder groups follow the same order. In an `ex`/`from` clause, one or more list sources are joined lockstep by `cum`/`with`, with one same-clause binder per source joined by `cum`/`with`. An `ab`/`range` clause can join range sources with `cum`/`with`, with one same-clause binder per source; mixing `ex` collection sources with range sources is refused by name. Statically known unequal range lengths are refused (`E0924 itera_lockstep_length_mismatch`), including an empty implied range paired with a nonempty range. MIR and Rust admit unknown lengths in range-only heads for runtime checking. Other targets retain `E0925 itera_lockstep_length_unproven` for unproven explicit-only heads. In MIR, a dynamic range head checks exact lengths before entering the body and traps on a mismatch, after evaluating each axis once in source order and validating its written step. List lockstep likewise traps on a runtime length mismatch. `apud`/`at [..]` coordinates are named clause by clause, outer first, and one coordinate set is shared by all sources in a lockstep clause. Any written binder series opens with `sit`/`let` or `varia`/`mut` (`let mut` in English makes every head binder mutable). The entire binder series may be omitted when the body or a guard opens immediately after the head; every iterated value is then discarded. An empty typed constructor used as the source at a binderless `{}` boundary must be parenthesized, as in `for from (Empty {}) { … }`. Boolean `et`/`and` remains exclusively logical conjunction in source expressions without extra parentheses. `de` remains a unary key loop and cannot occur in a comma head. A bare comma after a source is not a clause. `per` belongs to a range expression, as in `itera ab 0 ‥ 10 per 2 sit i { nota i }`.
- In an `itera ... filum` lane body, `redde filum` (en `return thread`) ends only the current lane from any depth, including inside nested ordinary loops. Lanes are independent, so plain `redde` stays forbidden there; `redde filum` is forbidden outside a lane and inside a nested closure or reduction body. It takes no value: lanes publish results through their stores. `perge` (en `continue`) also ends the current lane when used at that lane's top level.
- A host `itera ... filum` lane body follows the kernel rules for effects and escaping errors. A direct host effect written in the lane body (such as `print`) is refused with `unproved_call_effect`, the same refusal the same effect gets inside a called helper. An error (`iace`/`throw`) that escapes the lane is admitted, and the winner is the lowest failing lane's first throw site in program order, identical at every thread count including 1. Outside `do batch` (`fac gregatim`, legacy `fac omnia`) it is delivered at loop completion to the enclosing `cape`/`catch` or caller; inside `do batch` it is delivered at the next host read or the `do batch` handler. Writes to mutated targets from other lanes on a failing loop are unspecified (partial): only the winning error is deterministic, and backends are not required to roll back lanes after the failing one. Fatal faults are unchanged.

**Range step and direction (`range_tail`, `per`).** Explicit two-bound ranges
`a ‥ b` and `a … b` count up when `a <= b` and count down when `a > b`.
Their optional `per` step is a *positive stride* applied in that direction, so
`10 ‥ 0 per 2` yields `10 8 6 4 2`, `0 ‥ 10 per 2` yields `0 2 4 6 8`, and
`10 … 0 per 5` yields `10 5 0`. Equal two-bound ranges walk the ascending way
(`5 ‥ 5` is empty, `5 … 5` is the single value `5`). The step never changes
which endpoint an explicit range includes: `…` includes its end only when the
progression reaches it.

Implied-zero `exclusive n` (la `ante n`) and `inclusive n` (la `usque n`)
forms are strictly ascending in iteration and reductions. `exclusive n` visits
`i < n` and is empty when `n <= 0`; `inclusive n` visits `i <= n`, is empty
when `n < 0`, and includes `i = 0` once when `n = 0`. Literal and run-time
negative bounds are accepted. The end and any written step are evaluated once
at range entry; the step must be positive even when the bound is non-positive.
In a comma-separated loop head, each clause enters once per enclosing iteration;
its bounds and step are evaluated and validated then, and not at all if an
earlier clause is empty.
Zero or negative steps trap with `range step must be positive`. Empty implied-range reductions yield
the identity for `sum`, `product`, `count`, `all`, and `any`, and `none` for
`max`, `min`, and `first`.

A range value carries its step in its type: `range<T>` has step 1, and
`range<T, S>` carries the compile-time constant `S > 0`, as in
`let range<signed, 2> evens ← 0 … 10 step 2`. A step in a value position must be a
positive integer literal; a run-time step remains inline in `for range` and
bracket windows and is rejected elsewhere (`intervallum_value_step_unsupported`).
A stepped range takes integer bounds only; an `instans` bound takes no step
(`intervallum_step_bound_not_integer`). The grammar admits a stepped range as
a clamp target (`↦` or `clamp`), in `inter` and `union`, and in equality
across different steps, but these are named rejections, never silent drops of
the step.

A range binder declared `varia` is a fresh per-iteration copy of the walk's
counter. A write to it inside the body (`itera ab 0 ‥ 6 varia i { i ← i + 1 }`)
changes only the body's copy and never steers the loop, so the example visits
`0 1 2 3 4 5`. In an `itera ab` product each binder is refreshed once per
iteration of its own axis.

**Iteration order.** A type whose order is part of its value iterates in that
order. `lista` iterates by index. `textus` iterates its characters in order.
`tabulae` (the ledger) iterates its entries in insertion order; updating the
value of an existing key keeps the key's position, and removing a key then
adding it again appends it. `tensor`, `vector`, and `matrix` iterate by index,
outer axis first (row-major). Two equal values always iterate identically; for
a `tabulae` the order is part of its value, so two ledgers with the same
entries in a different order are not equal.

`copia` and `tabula` iterate in unspecified order. The order is not promised
and not deliberately random; backends may differ. When order matters, sort
explicitly with the sort expression (`ordinata via ascendens ex xs`; en `sort via asc from xs`, and `sort via asc ref m` for a map's keys), or use a `tabulae`. `≡` on these types stays structural and does
not depend on order.

**Set display.** `print`, a `§` hole in a template and a composite print show a
`copia` in the list shape: `[3, 7]` for a `copia<signatus>` and `["x"]` for a
`copia<textus>`. Each element renders exactly as it renders inside a `lista`,
through the display tokens of the code locale (`true`/`false`/`none`/`tuple`
in `en`, `verum`/`falsum`/`nihil`/`iuncta` in `la`); an empty set prints `[]`.
The element order is the set's iteration order above: unspecified, not
promised, and not sorted by the print. A program that needs a stable printed
set sorts a list first (`s ↦ lista<T>`, then `.sort()`). A conforming target
prints the same list shape up to element order.

There is no iteration interface. `itera ex` works on the built-in iterable
types and on cursors. A user type that should be iterable exposes an ordinary
method that returns a cursor (`itera ex arbor.nodi() sit n`); nothing is
called implicitly.

**Changing the collection inside its own loop.** The rule is about the shape of
the collection being walked (how many entries, in what order), not about what
is inside an entry.

- A method that changes the shape or order of the collection, called directly
  on that collection inside its own loop, is rejected
  (`E1192 loop_collection_shape_change`). That covers `lista` `appende`,
  `extende`, `decapita`, `detrahe`, `inverte` and `ordina`, `copia` `adde` and `dele`, and
  `tabula` `pone` (even when it would only update a value) and `dele`. A
  worklist that must see its own additions uses a queue with an `itera` head `dum` (en `for` head `while`) continuation guard.
- A bracket store is not checked at compile time. `xs[i] ← v` and `m[k] ← v`
  are accepted inside the loop. A bracket store that adds a key to a `tabula`
  or `tabulae` during a loop over it traps with `map changed size during
  iteration`, the same on every target.
- A change through another name for the same collection, through a method on
  an object that holds the collection, or through a function the collection is
  passed to is not guarded at compile time or at run time. Behaviour may differ
  between targets: on an append, some targets cover the entries present when
  the loop started and others also visit the new entries; on a removal, a
  target may skip an element or trap. Do not file such a difference as a
  defect; it is a known, accepted gap that may be closed later.
- Updating the elements themselves is never covered by the rule. A loop over a
  `lista` of objects that passes each object to a function as `mut` keeps
  working.

### Switch/Match

`discerne` is a statement, not an expression. A value chosen by a match comes
from a function whose arms each `redde`. The compiler checks exhaustiveness
and definite return, and the function can be tested on its own.

Coverage is checked as a pattern matrix. Each scrutinee has a space: the
variants of an `ordo` or `discretio`, the members of a union, and `bivalens`
as the closed set `{verum, falsum}`. A match over several scrutinees is
checked over their product, so `discerne a cum b` over two `bivalens` values
needs all four combinations or a `ceterum`. A missing variant or combination is
an error that names one uncovered case. The multi-subject form parses today —
subjects and an arm's patterns are separated by `cum`
(`casu verum cum falsum`) — and its coverage is checked over the product,
but its lowering is **admitted, not shipped**: the Rust
emitter lowers it, while the MIR runner, TypeScript, Go and Haskell reject it (for example `unsupported MIR lowering: multi-subject discerne before
switch MIR lowering`). Open types (`signatus`, `textus`, …)
are complete only with a catch-all arm. When coverage cannot be computed for a
pattern kind, the compiler warns that it was not checked; it is never silent.
`elige` keeps its switch meaning: over an open domain, a missing `ceterum` is
an implicit no-op default, while a closed domain is checked.

### Pattern Matching

Patterns are flat. A `casu` arm names one variant and binds its fields, or names one literal
value; it does not match inside those fields. Nested patterns are left out for
simplicity, not because they cannot be checked: a `discerne` inside an arm is
two flat exhaustive switches.

An arm names a member of the scrutinee's closed set. A bare name that is not a
member is rejected (`E0867 discerne_arm_not_member`); it never becomes a
binding, and the diagnostic names the set's members and the nearest member
spelling when one is close. `_` matches anything, and `ceterum` is the default
arm; those are the only two wildcards. How the parser classifies an arm name
internally (a type name, a variant name, or a plain identifier) is not part of
the language.

A negative number pattern is written with a leading minus (`casu -1`,
`casu -∞`). The lexer never signs a number, so the pattern claims the sign;
`-` before anything else is not pattern syntax.

`discerne` matches a closed set and nothing else: the variants of an `ordo` or
`discretio`, or the members of a union (`casu signatus sit n` over
`signatus ∪ textus`). It is not a generic "match this thing" keyword. A type
pattern that is not a member of the scrutinee's closed set is rejected
(`E0870 discerne_pattern_not_in_closed_set`). That covers numeric-width
patterns (`casu u32` over a `signatus`) and length-shaped patterns (`casu
lista<signatus, [4]>` over a `lista<signatus>`; bounded `textus` and `ascii`; tensor figures). Ask an integer's width or range with a `⊨` type test,
and ask a length with `.longitudo()` in a `si`.

There are no range patterns (`casu 1 ‥ 5`). Test the range with `si` inside the
arm.

A NaN pattern is rejected. NaN never equals itself, so it could never match;
test for NaN with `si` instead.

### Guards

Match arms have no guards. `discerne` is one arm per variant, and a guard
would split one variant's logic across several arms. Nest a `si` in the arm
instead.

### Destructuring Extraction

Destructuring is flat. A nested pattern such as `[[a, b], c]` is rejected;
destructure the outer value, then the inner one on another line.

Parameters are not destructured. A pattern in a parameter slot would hide the
parameter's type from a type-first signature. Destructure in the body.

A rest binding (`ceteri`, en `rest`) depends on the subject: an array subject
binds the tail; a labeled tuple subject binds a tuple of the labeled elements
not bound by name; a genus or record subject binds the fields not bound by
name as an anonymous record, printed in record form without a genus name
(`{ name = value, … }`). The genus
case needs the subject's record type to be known at lowering — from an
explicit type annotation or a declared callable return; a subject whose type
is not known binds the whole value unchanged.

### Control Transfer

`rumpe` and `perge` take no label. They apply to the nearest enclosing loop.
A nested search that needs an early exit from an outer loop becomes a
function that `redde`s.

- `redde exspecta <expr>` awaits a compatible promise and returns its success
  value from a `fiet` function.
- `exspecta` awaits a compatible promise to completion and discards any success
  value.
- `cede` is statement-initial yield from `fiunt` / `flumen`; it is not an
  expression-form await.
- `cede exspecta` awaits a compatible promise and yields its success value
  from a `flumen` function.
- Await is statement-boundary only: bind with `← await` / `↢` or lift it.

---

## Error Handling


- `cape` attaches to the structured forms whose productions name `catchClause`: conditional arms, `itera`, `elige`, and `fac`. It does not attach to arbitrary bare blocks.
- Use the explicit do block when a standalone block needs a handler: `fac { ... } cape err { ... }`.
- `iace` = throw (recoverable), `mori` = panic (fatal).
- A same-line `si <expr>` guard on `iace` and `mori` is line-sensitive parser sugar: `iace val si cond` desugars to `si cond { iace val }` at parse time. Its canonical, compression-safe spelling is the expanded `si` block. A source compressor must expand this sugar before removing line breaks; the guarded shorthand remains under language review.
- `adfirma` is a runtime invariant check. It desugars conceptually to `mori "msg" si !cond`, with the positive condition kept in source form and the inversion applied during lowering. The optional particle is `mori` (en `panic`): `adfirma cond mori msg` / `assert cond panic msg`. Bare `adfirma cond` stays legal. An `adfirma` failure is fatal and uncatchable by `cape` (it lowers to a panic, not a `Result`-channel error); in test context the harness isolates each `proba` so a failed assertion ends that test without ending the suite.
- `requirit` is the recoverable require statement (en surface `require … throw …`), the typed-error-channel twin of `adfirma`. `requirit cond iace err` desugars to `si non (cond) { iace err }` at lowering; the thrown value enters the function's `⇥ E` channel and is catchable by `cape`/`fac`, unlike `adfirma` (fatal). A `requirit` statement in a `⇥`-less function is a compile error, same as `iace`. The particle is `iace` (en `throw`) and is required.

- `reice` is the reject statement (en surface `reject … throw …`), the boolean opposite of `requirit`. `reice cond iace err` desugars to `si (cond) { iace err }` at lowering — it throws when the condition holds, where `requirit` throws when it fails. The thrown value enters the function's `⇥ E` channel and is catchable by `cape`/`fac`. A `reice` statement in a `⇥`-less function is a compile error, same as `iace`. The particle is `iace` (en `throw`) and is required.
- `@ conversio` (en `@ conversion`) on a top-level `functio` declares an admitted error conversion: the parameter's type is the source error, the return type is the destination, and the compiler enrolls that ordered pair so a propagating `⇥ E` failure converts at the boundary instead of needing a per-caller wrapper. The marker is bare and the conversion is an ordinary function outside any union body; only a direct (source, destination) row is admitted — a missing row fails closed and is never auto-composed into a chain. The earlier union-arm form (the marker carrying a payload inside a `discretio` body) is retracted.
---

## Expressions

### Operators (by precedence, lowest to highest)


**Postfix tensor transpose (`⊺`, U+22BA):** `value ⊺` sugars `transpose`/`Transpose`, swapping last two axes: `[...,M,N]` to `[...,N,M]`; leading dimensions preserved. Rank-one refused with `E1162`. `ᵗ`/`⊤` lookalikes; `ᵀ` retired. `a ⋅ b ⊺ ∇ [x]` parses `(a ⋅ b ⊺) ∇ [x]`.

**Postfix superscript integer powers (`x²`, `r⁻¹`, `evolve¹⁰`):** a superscript integer exponent is an optional superscript minus `⁻` (U+207B) followed by one or more Unicode superscript decimal digits `⁰¹²³⁴⁵⁶⁷⁸⁹` (U+2070, U+00B9, U+00B2, U+00B3, U+2074–U+2079). It is parsed at the postfix tier (`call_expr`), preserved as its own semantic glyph call across HIR and formatting round trips, and evaluates its receiver once. Direct numeric superscript powers (`x²`, `x³`, `x¹⁰`, valid `x⁻¹`) expose **no alternate failure channel** (requiring no `⇥`/`⊥`/`cape` handler for the power itself, and failing `CallDefaultOnInfallibleCall` if placed directly in `⊥`) and **trap** on genuine runtime operation failure (even inside a `⇥` function or `fac`/`cape` block), whereas explicit `.power(n)` calls retain their receiver's failure contract (`E1137` if unhandled) even when the exponent is a literal, named constant, or folded expression. Ordinary IEEE float `NaN` and `±∞` remain values rather than traps, destination stores keep their own checks/rounding/overflow behavior, statically invalid exponents keep their compile-time diagnostics (such as `E0978` on negative integer exponents), and finite mapping powers (`f²` vs `f.power(2)`) keep their iteration contract. There is **no** ASCII caret (`^`) power operator; use `.power(n)` for computed exponents.

- **Precedence and adjacency:**
  - `x⁰`, `x¹`, `x²`, `evolve¹⁰` — single- and multi-digit non-negative exponents (`x.power(0)`, `x.power(1)`, `x.power(2)`, `evolve.power(10)`).
  - `x⁻¹`, `x⁻¹²` — superscript minus with digits (`x.power(-1)`, `x.power(-12)`).
  - `-x²` vs `(-x)²` — unary minus binds looser than postfix, so `-x²` parses as `-(x²)` and `(-x)²` applies the power to `-x`.
  - `(a + b)²` — parenthesized receiver; `x² + y²` parses as `(x²) + (y²)`.
  - `f(x)²`, `a.b²`, `a[i]²`, `evolve²(seed)` — left-to-right postfix chaining (`(f(x))²`, `(a.b)²`, `(a[i])²`, `(evolve²)(seed)`).
  - `x²³` vs `x² ³` / `(x²)³` — adjacent superscript digits form one multi-digit exponent (`23`); whitespace-separated or parenthesized superscripts chain left-to-right as `(x²)³` (and the formatter emits `(x²)³` to prevent collapsing).
  - Text/string/template literals (`"x²"`, `` `x²` ``) and ordinary identifiers are unaffected.
- **Malformed and oversized exponents:** bare `⁻`, repeated `⁻⁻²`, or embedded minus `²⁻³` fail in the lexer with `E2062` covering the contiguous superscript span; magnitudes exceeding `u64::MAX` fail with `E2063`.

**Tensor permute and concat (zero underscores in both packs; no alias):** `x.permute<T>()` (la `x.permuta<T>()`) takes one target tensor type, like `view<T>()`, and yields a zero-copy strided view: axes match by `size` identity, then by distinct static extent; two moving equal extents with no unique match are `E1914` (`TensorPermuteDuplicateExtentAmbiguous`). `x.transpose(axis i, axis j)` overloads zero-argument transpose and swaps two constant static axes, equal extents included. `tensor.concat(axis k, [a, b, ...])` joins two or more peers on constant static axis `k`; off-axis extents agree statically or at runtime, and reverse-mode splits the cotangent into slices.

**Hadamard divide (`⊘`):** `a ⊘ b` is element-wise division, the divide
companion of `⊙`. It binds at the multiplicative tier with `*` and the other
glyph products, left-associative.

**Math constant (`π`):** `π` is an exact real literal, rounded once into
its receiving width: `3.141592653589793` in `f64`, `3.1415927` in `f32`,
and `3.14159265` in `d64`. Without an expected type it is `f64`. The glyph
`ℯ` is an ordinary identifier normalized to `e`; use `exp 1.0`, `exp x`,
or `x.exp()` for natural exponentials. There is no implicit multiplication:
`2 * π * r`, never `2πr`. Faber re-emission keeps the π glyph.

**Prefix math words (`sin x`):** the twelve trigonometric functions read as
prefix words that bind like the radicals, so `sin x * y` is `(sin x) * y` and
`sin (x * y)` takes the parenthesized operand. A word is sugar for the method
of the same name exactly where that method is legal: `sin x` is `x.sin()`,
`atanh x` is `x.atanh()`, and the same holds for `exp x`, `ln x` and `abs x`
(`x.exp()`, `x.ln()`, `x.abs()`). The set is closed: `sin cos tan`, the inverses
`asin acos atan`, the hyperbolics `sinh cosh tanh` and their inverses
`asinh acosh atanh`, plus the exponential `exp`, the natural logarithm `ln`,
the absolute value `abs`, `sigmoid` and the reciprocal square root `rsqrt`. All
seventeen are standard math names and canonical catalog keys, untranslated
across locale packs, as are `sqrt`, `cbrt`, `log10`, `sign`, `floor`, `round`,
`ceiling`, `truncate`, `power`, `clamp`, `rank`, `norm`, `ldexp`, `fma`,
`lerp`, `gelu` and `silu` (`gelu` and `silu` are float/tensor methods, not prefix words). `abs` keeps the receiver's meaning: on an
integer it is the integer `abs`. A word is
a prefix only in a unary operand slot, before a token on the same line that
can only start an operand: a non-keyword name, a number, `(`, a radical or a
rounding opener. Whitespace is required except before `(`, so `sin(x)` and
`sin (x)` are both prefixes. The word is never reserved, but a shadowing
binding causes its prefix forms to be refused with `E0504`.
Operand uses still refer to the binding: `sin - x` is subtraction, `sin(-x)` /
`sin (-x)` is the math form, and the ambiguous tight form `sin -x` (whitespace
before `-`, none after `-`) is rejected at parse time with `E1831`
(`math_word_tight_minus`). Multi-operand elementary math stays in method
form: `y.atan2(x)`, `y.hypot(x)`, `x.ldexp(k)`, fused multiply-add `a.fma(b, c)`
(single rounding in the receiver's float format; never expanded to separate
multiply and add), and linear interpolation `a.lerp(b, t)` (`a + (b - a) * t`,
accepting a scalar broadcast or equal-shaped weight `t` on shaped receivers).

**Radical prefixes (`√` `∛` `∜`):** the radical glyphs are spaced prefix sugar
and bind like unary `-` / `∼`, so `√ x + 1` is `(√ x) + 1`. `√` is sugar for
`.sqrt()` exactly where that method is legal (floats, float tensors, and `d64`
or bare `decimal`, where it returns the half-even square root at the operand's
own scale and takes a fatal arithmetic fault on negative inputs; an integer or
non-`d64` decimal operand is the `.sqrt()` error), `∛` is the real cube root of
the new `.cbrt()` (`∛ -8.0` is `-2.0`), and `∜` is `.sqrt().sqrt()` (NaN for
negative floats, fatal fault for negative `d64`). They are locale-invariant
math glyphs with no word twin.

**Rounding delimiters (`⌊x⌋` `⌈x⌉` `⌊x⌉`):** the paired rounding glyphs are
infallible sugar for `.floor()`, `.ceiling()` and `.round()` (nearest, ties to
even), alongside `.truncate()`. On both scalar floats/`d64` and float `tensor`,
`vector`, and `matrix` receivers, they yield an uncommitted whole number
(`ℝ → ℤ` with `ℤ ↪ ℝ`): unconstrained results default to `signed` (same-shape
`signed` for shaped receivers), integer destinations materialize directly under
their width and store policy, and float destinations or float peers (such as
`t - ⌊t⌋` or `out ⇇ ⌊x⌉`) embed directly in the target float carrier without an
`i64` detour. `.sign()` lifts elementwise preserving the float element type.

**Tensor edge policies:** `source.shift(offsets).edge<via Policy>()` resolves the
out-of-bounds cells of a shifted tensor view. The policy is a `via` argument:
`clamp`, `wrap` and `reflect` are built-ins, and a custom policy class can
supply a coordinate remap and optional value transform. English spells the
method `edge`; Latin retains `limes`. This locale projection changes no policy
semantics.

**Tensor lifting (FLD K4, K5):** the scalar operators lift to tensors elementwise with no grammar change. Shipped: `+` and `-` (binary and unary) against a scalar or an equal-shape tensor, `*` by a scalar, `/` and `%` by a scalar, `÷` on any shape (with the per-element result widths of the [Numeric model](#numeric-model)), `⊔`/`⊓` tensor against tensor, the comparisons `≺ ≻ ≼ ≽ ≅ ≇` (each yields a `tensor<bivalens>`; `≡` and `≢` compare whole tensors and yield one `bivalens`), the logic operators `et` / `aut` / `¬` on `tensor<bivalens>`, boolean-tensor mask conditionals (both arms evaluate), and `vel singula v` (en `coalesce each v`) when the elements are nullable: each nihil cell becomes the cell value `v` (`tensor_coalesce_element_nullable_required` when no cell can be nihil). A plain `vel` acts on the whole value, and a tensor is never nihil, so `t vel v` on a tensor is `tensor_coalesce_requires_each` (ruling 2026-11-16). The math methods `abs sqrt rsqrt cbrt exp ln log10 sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp2 log2 expm1 log1p sign floor ceiling round truncate` (canonical standard names, untranslated in every locale pack) and the rounding glyphs `⌊x⌋` `⌈x⌉` `⌊x⌉` lift the same way, alongside `atan2`, `hypot`, `ldexp`, fused `fma`, and `lerp` (scalar broadcast or equal-shape weight); the float functions need float elements, and a user function is never lifted (`tensor_function_not_lifted`). Tensor `≈`/`≉` are deferred (`tensor_approx_comparison_deferred`), and `*` or `/` between two tensors (or any two aggregates) is rejected naming the glyph (`tensor_multiply_requires_glyph`, `elementwise_division_requires_glyph`): write `⊙ ⊘` per element or `⋅` for contraction. Lifting runs on the MIR runner (the math methods also lower on Rust); every other emitter fails closed (`tensor_lift_unsupported_on_target`). A numeric `list` takes the same per-element comparisons `≺ ≻ ≼ ≽ ≅ ≇` against a list of equal length or a scalar and yields a `list<bivalens>`; `≡` and `≢` stay whole-value, and a list of bits has whole-value equality only (`lista_bits_whole_equality_only`).

**Integer-target cross-entropy:** `logits.cross_entropy(ids[, weights])` takes float logits `[B,V]`, `i32`/`u32` IDs `[B]`, and matching float weights `[B]` (default 1). Returns the weighted mean of `logsumexp(row) - row[id]`. Zero weights skip reads and give exact zero gradients. Invalid active IDs, negative/nonfinite weights, and overflowing or zero totals fault. The fused device ABI is `f32`, with logits-only AD; dense is separate.

**Division (`/` and `÷`):** both bind at the multiplicative tier with `*`,
left-associative. `/` floors on integers and `%` takes the divisor's sign; `÷`
is true division and yields a float (`f32` for 8- and 16-bit integer operands,
`f64` otherwise). See [Numeric model](#numeric-model).

**Real–complex arithmetic:** `+`, `-`, `*`, `/`, and `÷` accept a complex
value and a signed binary float of the same component type, in either order.
The real operand is lifted to a complex value with a zero imaginary component;
unequal widths are `E1119 complex_operand_mismatch`. Numeric literals in these
operations are shaped to the complex operand’s component type.

**Extrema (`⊔` / `⊓`):** `a ⊔ b` is the maximum and `a ⊓ b` the minimum of
two values. They are pure arithmetic operators at the additive tier with `+`
and `-`, left-associative: `a ⊔ b ⊓ c` is `(a ⊔ b) ⊓ c`. At expression start,
`⊓` and `⊔` are prefix reduction heads equivalent to `reducta via minima` and
`reducta via maxima` (`en` `reduce via min` / `reduce via max`), sharing the
same reduction rules for grouping, filters, empty groups, and fallbacks.

**Into (`⇇`):** The `(value, target)` pair determines the operation. For tensors, `target ⇇ value` copies into existing storage. It binds above assignment and below ternary: `output ⇇ (q ⋅ kt) ⊙ s` copies the whole product. The destination is a writable local, parameter or field, or an inline leading-axis index, sized slice or explicit `formata` (en `view`) on such storage. Immutable targets are `copy_into_target_immutable`; saved/strided views and two-argument slices are `copy_into_target_view`. Inline windows also check as `mut` arguments of the window's shape. Source and destination must have equal element types and shapes (`copy_into_type_mismatch`, `incompatible_tensor_index`); symbolic shapes compare in declared-symbol space. A runtime mismatch traps. Direct and saved windows alias their whole backing root, including `←` aliases; overlapping copies are `copy_into_alias` even at different offsets. Value-position `view<_>()` remains fresh. Host MIR lowers windows as views. Whole-tensor `←` rebinds a host parameter; it cannot rebind a kernel output buffer (`mut_tensor_param_rebind`).

When `target` is a `Sink<T>` (a sinking contract type, list, set, or channel send view), `target ⇇ item` adds one item and traps on write failure, unlike `target.sink(item)` which reports on `⇥ E` (do not rewrite one into the other when failure handling matters). The item must match element type `T` with no implicit conversion: after `import from "norma:console"`, `console.out ⇇ "§"(n)` and `console.err.sink("warning: §\n"(name))` are legal while `console.out ⇇ n` is not. Exception: `buf ⇇ (val ↦ list<b8, [K]> via le|be)` into mutable `list<b8>` appends a sized numeric scalar’s encoded bytes directly without an intermediate list (receiver before value, trapping on failure). The conversion must be written directly, without recovery, and still requires the matching width and endian hint; a saved byte-list value or a vector source is not this exception. Sinks add no newline or framing. Writability matches `target.sink(item)`: a `let` list is immutable, a stateless-sink module constant is accepted, and `⇇` into a looped collection is `loop_collection_shape_change` (like `append`). Channel send views implement `Sink<T>`, so `m ⇇ "ping"` is legal.

Undefined pairs report `into_pair_undefined`. Lists use `⇇` for item insertion and `←` for whole-list rebinding; scalars, vectors and matrices use `←`. The `⇇` statement yields `vacuum`: `a ⇇ b ⇇ c` is `copy_into_chain`, and `x ← a ⇇ b` is `copy_into_value_used`. A callable target is `transfer_sink_retired`. The parser recovers from `⇜` with `sink_into_glyph_retired` (use `⇇`); mixed chains are still `copy_into_chain`.


**Conversion-directed assignment (`↤` / conversio-assign):** `place ↤ value`
evaluates the right side, converts it to the statically known type of the left
place through the existing `↦` route, then assigns. It binds at the same
precedence as `←` and is right-associative; the `⊥` default (`inline_default`)
is **legal only on `↤`** — a `⊥` after ordinary `←` is rejected, and in a
right-associated `↤` chain the default attaches to the nearest `↤`. The
operator is preserved verbatim through syntax and emission; it is never
rewritten to `←` or `↦`. Typed `fixum`/`varia` initializers accept `↤`
(convert to the written type, then initialize); `fixum _`, `sit`, and untyped
destructuring have no concrete destination and are rejected.

The rounding hint on `↤` takes the same `via` word as `↦` (`via floor|ceil|half_even|trunc`): `a ↤ x via trunc ⊥ 0` converts `x` to the type of `a` with the hint, and the clause binds tighter than the `⊥` default.

`⊨` and `⊭` test a type — including a declared or imported one —
and never inspect float bit patterns or convert values. A value spelling on the
right is rejected in the reader's own words (`E1133`), pointing at the equality
family; in particular `∞` and `NaN` are values, not types. Float scalar
classification uses the zero-argument Boolean methods `x.finite()`,
`x.infinite()`, and `x.nan()` (mirroring scalar text classification methods such as
`c.digit()` and `c.ascii()`), each evaluating `x` once across host and kernel
targets. The null type is the one type spelling that also
names a literal slot: `x ⊨ nihil` tests the null *type*, while the null *value*
is `nulla` (`null` in the English reader).
Use `≡` / `≢` for structural value equality, `≅` / `≇` for promoted exact equality (same value after numeric widths join), `≈` / `≉` for fuzzy equality (tolerance match with Python-isclose defaults: rel_tol 1e-09, abs_tol 0.0), and `↦` for runtime conversion.

Retired predicate keywords are not prefix unary syntax. Use `expr ≡ verum`,
`expr ≡ falsum`, `expr ≡ nulla`, `expr ⊨ nihil` (the null *type* test),
`expr ≺ 0`, or `expr ≻ 0`.

The ASCII spellings `<` and `>` are not comparison operators — they are generic delimiters only. The parser rejects one in comparison position with `PARSE030 comparison_ascii_retired` (operator ruling TZ-2); write `≺` and `≻`.

Ordering comparisons (`≺`, `≻`, `≼`, `≽`) between two `textus` values compare
the whole strings in Unicode code-point order. They do not use locale
collation.

**Membership (`∈`, `∉`).** `x ∈ xs` tests whether `x` is an element of the
right operand and `x ∉ xs` is its first-class negation (not sugar over `¬`);
both sit in the comparison tier with `≺ ≻ ≼ ≽`. One operator covers two
meanings, chosen by the type of the right operand: a collection (key
membership for a `tabula`) or a range. The glyphs have no ASCII spelling, and
they never apply to text: a `textus` right operand is rejected with a
diagnostic that points to the `contains` method. The former keywords `intra`
and `inter` are retired from the grammar.

**Set and range inclusion (`⊂`, `⊆`, `⊃`, `⊇`).** `a ⊂ b` (strict subset /
strict sub-interval), `a ⊆ b` (subset or equal / sub-interval or equal),
`a ⊃ b` (strict superset / strict super-interval), and `a ⊇ b` (superset or
equal / super-interval or equal) sit at the comparison tier alongside
`≺ ≻ ≼ ≽ ∈ ∉` with no ASCII spelling. They are backed 1-to-1 by the methods
`subset`, `subseteq`, `supset`, and `supseteq` on matching-element `copia<T>`
pairs (`(copia<T>, copia<T>) → bivalens`) and matching-bound unit-step
`intervallum<T>` pairs (`(intervallum<T>, intervallum<T>) → bivalens`). Range
inclusion compares represented point sets, accounting for inclusive (`…`) vs
half-open (`‥`) endpoints and empty ranges. Non-set/non-range operands report
`E1773 inclusion_requires_set`, mismatched element or bound types report
`E1774 inclusion_operand_type_mismatch`, and stepped ranges report
`E0907 intervallum_value_step_unsupported`.

**Format operator (`¶`, U+00B6):** `value ¶ "spec"` renders a
built-in value as `textus`. It pairs with `§`: `§` marks *where* a value
goes, `¶` says *how* it is shown — `"Summa: §"(pretium ¶ ".2")`. `¶` is an
**operator, not an arrow**, because it cannot fail: it is a pure
computation like `+` or `≡`, with no state change, no control flow, and no
failure path. A malformed spec, or a spec that does not fit the left side's
type, is a compile error (pass 1 checks only that a literal is present; pass
2 validates the spec against the left side's type) — a computed spec is
rejected. `¶` binds looser than arithmetic and tighter than comparison
(`a + b ¶ ".2" ≼ 100 ¶ ".2"` is `(a + b ¶ ".2") ≼ (100 ¶ ".2")`) and does not
chain (a second `¶` is `format_chained`). `¶` stays closed to built-in types
(numbers, `textus`, `instans`); a user type formats through an ordinary
function. Holes (`§`, `§N`, and the named form) stay pure substitution and
gain no spec slot.

The spec vocabulary is one fixed pattern for every type, each type accepting
only the parts that make sense: `[fill][align][sign][0][width][.precision][kind]`.

- **Numbers:** `.2` precision (`12.50`; integers pad too, so `42 ¶ ".2"` is
  `42.00` and integers/floats line up in one column); width (`"5"` →
  `   42`, right-aligned by default); `0` zero-pad (`"05"` → `00042`); `<`
  `>` `^` align, with an optional fill character before the align (`"*^7"` →
  `**42***`); `+` always shows the sign; integer kinds `d` (decimal), `x`/`X`
  (lower/uppercase hexadecimal), `b` (binary), and `o` (octal); `e` is
  scientific for numbers. Parts are combinable (`"08x"`). Radix kinds including `d` reject
  precision and format negative values as a sign followed by the magnitude.
- **`textus`:** fill, align, width, and `.N` — **truncate to N Unicode scalars**
  (`textus[1]`), following C `%.3s` / Python `{:.3}` / Rust `{:.3}`
  (`"Aurelia" ¶ ".3"` = `Aur`). `.N` is precision on numbers, maximum length
  on text — the same split those languages use.
- **`instans`:** named presets only (`iso`, `date`, `time`); no
  strftime-style patterns (norma work, if ever).
- **Left out on purpose:** thousands separators (country-aware, so library
  work, not this operator) and computed specs.
- **Split from `↦`:** `↦ ascii[N] via hex` is exact conversion — fixed width,
  fails if the value does not fit; `¶` is display — width is a minimum that
  grows to fit, and never fails.
- **No word twin:** `¶` is the same glyph in every locale.
- `d64` decimals print as decimal numbers: with a spec, exactly what the
  spec says (`12.5 ¶ ".2"` is `12.50`, digits cut below the carrier's scale
  round half-even); without one, the shortest form with trailing zeros dropped
  (`12.5`, `12`).

**Edge-case outputs:** `NaN` / `∞` / `-∞` print as `NaN`, `∞`, `-∞`
(precision does not apply); a negative number in hex/bin/oct prints sign plus
digits (`-42 ¶ "x"` = `-2a`), not two's complement (`↦ ascii[N] via hex` stays
the strict tool and rejects negatives); `textus` width counts Unicode scalars
(characters), not screen columns (an emoji with a skin-tone modifier counts as
2; screen-width alignment is library work); `instans` outside years 0–9999
with `"iso"` uses ISO 8601's extended form (`+10000-01-01`).

**Static type ascription (`∷` / verte):**

The `∷` glyph (U+2237, "proportion") explicitly ascribes a target type to an expression. Use it when the source expression already exists and the compiler needs a static target shape:

- Primitive/alias → cast (no runtime effect): `data ∷ textus` → TypeScript: `(data as string)`
- Built-in collection → target-shaped collection value: `[1, 2, 3] ∷ lista<signatus>`
- Variant expression → enum/interface target ascription: `finge Click { x ← 10 } ∷ Event`

Prefer typed construction for ordinary `genus` values and `vacua` for ordinary empty collection values:

```fab
sit _ point ← Point { x ← 10 }
sit lista<signatus> xs ← vacua
```

Only the `∷` glyph is accepted as the postfix static type-ascription operator. The Latin forms `qua`, `innatum`, and `novum` were aliases and have been removed (see verte-alias-clean-break).

**Shaped conversion:** `value ↠ ElemType` names a scalar element type and
preserves container family and shape; `place ↞ value` and typed `sit`/`varia`
initializers use the declared shape. Both mirror scalar `via` and `⊥` tails;
assignment is right-associative and needs a concrete place. Fixed-rank numeric
or complex tensors, vectors and matrices qualify (CLIF converts both complex
components; other targets fail closed). Each element uses scalar conversion and
default rules. Same-family `↦`/`↤` are rejected; cross-family, codec and
capacity conversions use scalar arrows.

**Runtime conversion (`↦` / conversio):**

The `↦` glyph (U+21A6, "rightwards arrow from bar") is the runtime value conversion operator. Unlike `∷` (compile-time cast), this performs actual parsing/conversion that can fail:

- `"22" ↦ signatus` → Rust: `"22".parse::<i64>().unwrap()`
- `"bad" ↦ signatus ⊥ 0` → Rust: `"bad".parse::<i64>().unwrap_or(0)`
- `42 ↦ textus` → Rust: `42.to_string()`
- `n ↦ ascii[N] via hex|bin|oct` — shipped; fixed-width lowercase digits, zero-padded to `N`, with overflow and negative sources rejected.
- `n ↦ ascii[_] via hex|bin|oct` — shipped for const-foldable signatus sources; the hole is solved to the source digit count. Runtime sources leave the hole unsolved and require explicit `N`.

**The `via` clause.** A convert hint is a clause on the conversion, not a type argument: `"ff" ↦ i32 via hex`, `65 ↦ textus[1] via code`, `lista<b8>[0 ‥ 2] ↦ u16 via le ↦ b16 ↦ f16 ↦ f32`. The grammar is `conversio_expr := '↦' type_annotation via_clause? inline_default?` and `via_clause := 'via' IDENTIFIER`.

- `via` is contextual: it is claimed only on the conversion's own line, immediately after the target type. Everywhere else it is an ordinary identifier (radix corpora contain 186 real uses of `via` as an identifier: gradus 129, examples 29, inferentia 26, norma 2).
- The hint (`hex`, `bin`, `oct`, `be`, `le`, `code`, or the rounding words `floor`, `ceil`, `trunc`, `half_even`) is a tokenless, contextually claimed policy word that selects the conversion row, or an enclosing `<via V>` policy parameter (forwarded and substituted at specialization). It is not part of the target type. Like every other built-in word it is lower case and carried by the installed pack's lexicon (see Identifier Naming); the word `via` itself is per-locale (`via` in en and la).
- An unbounded `<via V>` policy parameter in a conversion `via` clause is validated at specialization against the concrete conversion rows (operation, operand/result types, capacity, and fallibility); an incompatible binding is `E1360` (`conversio_via_policy_param_mismatch`). Its failure context must stay policy-independent (an inline `⊥` recovery, an explicit `⇥ E`, or a plain `do/catch`); a bare deferred conversion inside an inferred error sink or `capta` trap hole is `E1788` (`conversio_via_policy_param_inferred_sink`).
- The clause binds tighter than the `⊥` default: `x ↦ u32 via hex ⊥ 0` is `(x ↦ u32 via hex) ⊥ 0`. Conversions chain, each hop with its own clause.
- Whether a hint is known, and whether the target takes one, is semantic (lowering and typechecking), not grammar.

**Retired spellings.** Previously, a hint was written as the second type argument of the `↦` target (`ascii<N, hex>`) or as a bracketed tail (`lista<b8, 16><le>`). Both are rejected at parse time (`conversio_hint_type_argument`, `conversio_hint_tail_argument`); the `via` clause is the only spelling.

The hint selects the conversion row. `hex` / `bin` / `oct` / `be` / `le` / `code` are tokenless, contextually claimed policy words in the `via` clause, not new `baseType` productions. For ascii output, `hex` / `bin` / `oct` select the lowercase fixed-width digit pack; the hint is not part of type identity. Target support is not a grammar production (see Target Support).

- `"ff" ↦ i32 via hex` — shipped; text parse at radix 16 (`bin` = 2, `oct` = 8). hex/bin/oct text parse is unchanged by endian hints.
- `lista<b8>[lo ‥ hi] ↦ W via be` / `… ↦ W via le` — endian unpack of an exact-width window (`W` is `i16` / `i32` / `i64` / `u16` / `u32` / `u64`; window length 2 / 4 / 8). Shipped on rust, the MIR runner, Go, and TypeScript. TypeScript `i64`/`u64` stay fail-closed (JS number is not exact). A `lista<b8>` itself has no endian; `lista<b8> ↦ u32` without `via be` / `via le` stays rejected. A short window fails (no pad).
- `lista<b8>[lo ‥ hi] ↦ f16|bf16|f32|f64 via be|le` — float endian unpack of an exact-width window: 2 bytes for `f16` and `bf16`, 4 for `f32`, 8 for `f64`; a short window fails and `via be` / `via le` is mandatory. Half floats: checker and MIR/CLIF support; MIR interpreter declines (`BYTES_ENDIAN_WIDTH_UNSUPPORTED`); external Rust emitter unconfirmed.
- `lista<b8> ↦ tensor<E, [d1, …, dk]> via le` / `… via be` — bulk faithful reinterpretation of a byte string as a typed tensor (shipped on the checker and the MIR runner). The source is `lista<b8>` or the bounded `lista<b8, [N]>`; each target extent is a literal or a run-time size read from an in-scope binding (`size n`, la `magnitudo n`); `E` is `u8` / `i8` / `i16` / `u16` / `i32` / `u32` / `i64` / `u64` / `f32` / `f64`, or a genus with a fixed byte layout (a record row, below). The `via le` / `via be` hint is required for every element wider than 8 bits (no hint, or any other hint, is `E1379` (`list_b8_to_tensor_unspecified`); an element outside the set is `list_b8_to_tensor_element_unsupported`) and is optional on an 8-bit element (`u8`, `i8`), which has no byte order: a lone `via le` or `via be` there is a no-op, so width-generic byte decoding holds at 8 bits too. Element `i` occupies bytes `[i·w, (i+1)·w)` for element width `w`, in row-major order (last index fastest), read in the byte order of the hint. It is pure bit reinterpretation with no numeric conversion: NaN payloads, `-0.0` and subnormals survive exactly, as in the scalar window rows. The byte length must be exactly `product(shape) · w`, with no truncation and no padding; a mismatch is a recoverable error (`cape`, `⊥` and `⇥` apply, and outside `main` a bare `↦` needs a handler), and a compile error (`E1377` (`list_b8_to_tensor_length_mismatch`)) when the source length is statically known (a `|...|` literal or a constant window). A run-time extent (`tensor<f32, [2, size n]>`, with `n` an in-scope binding) is checked when the conversion runs: the byte length must equal `product(shape) · w` for the extent values at that point, with the same recoverable error on a mismatch as for literal extents. On Rust a `size` parameter or an expression extent (`size (n - 1)`) is still declined by name (`rust_list_b8_to_tensor_runtime_extent_unsupported`); read a local binding instead. The reverse is the whole-tensor byte encode, `tensor<E, shape> ↦ lista<b8> via be|le`: every element, in row-major order, becomes its `E`-width bytes in the byte order of the hint, so the byte count is the element count times the width and a round trip returns the tensor (shipped on the MIR runner and Rust; Go, TypeScript, Swift and several MIR targets decline it by name). The list form `lista<E> ↦ lista<b8> via be|le` below is its list counterpart. A genus element (`tensor<Block, [n]>`, where `Block` is a non-generic genus whose fields all have a fixed size: sized numerics, register vectors and fixed-size `lista<…, [N]>`; a nested genus, text or a nullable field has no fixed layout) is a record row: it takes `via le` only, because the row's byte image is the little-endian layout of its fields (`via be` is `E1378` (`list_b8_to_tensor_record_big_endian`), and no hint is `list_b8_to_tensor_unspecified`). The row width comes from that layout, so the byte length must be a whole number of rows and exactly `product(shape) · row width`; the checker cannot see the layout, so every length mismatch is a recoverable run-time failure with a stable issue (`runner_list_b8_to_tensor_record_truncated`, `…_trailing_bytes`, `…_misaligned`, `…_overflow`), and a genus with no fixed layout is refused by name (`list_b8_to_tensor_record_layout_refused`). The runner keeps the rows as the bytes and decodes one only when an element is read; a field store through an element (`t[[i]].f ← v`, also `↑`/`↓`) decodes the row, changes the field and stores the whole element back into the tensor, so the write is never lost. Worked example: `|00 00 80 3f 00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40 00 00 c0 40| ↦ tensor<f32, [2, 3]> via le` prints `[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]`, and `|01 02 03 04| ↦ tensor<u16, [2]> via be` prints `[258, 772]` where `via le` prints `[513, 1027]`.
- Complex tensor byte codecs: `lista<b8> ↔ tensor<complex<T>, S> via le|be` (la `complexus<T>`) encode `[re, im]` in row-major order, with byte order applied per component. A byte-aligned component and an explicit endian hint are required (`E1353 complex_endian_width_unsupported` / `complex_endian_hint_required`); decode requires exactly `product(S) · 2 · sizeof(T)` bytes, with a recoverable run-time length failure. MIR runner and CLIF implement this; other targets decline.
- `lista<bN> ↦ lista<E>` / `lista<E> ↦ lista<bN>` — bulk conversion between a raw-bits list and a numeric list (a `via le` / `via be` clause exactly when the bit width changes, and never when it stays the same). A multi-byte same-width conversion (`lista<b16> ↦ lista<u16>`, `lista<b32> ↦ lista<u32>`, the signed twins, and back) takes no clause, and a clause written on one is `E1348` (`bits_via_clause_not_allowed`): no bytes are regrouped, so a byte order would mislead. On 8-bit elements (`lista<b8>` against `lista<b8>`, `lista<u8>` or `lista<i8>`) a lone `via le` or `via be` is an optional no-op, since one byte read in either order is the same byte; scalar `bN ↔ E` conversions refuse the clause at every width. A width change (`lista<b8> ↦ lista<u16>`, `lista<u16> ↦ lista<b8>`, `lista<b8> ↦ lista<b16>`, `lista<b8> ↦ lista<f32>`) requires the clause (`E1349` (`bits_via_clause_required`)): each source element is written as width/8 bytes in the byte order of the clause and the byte stream is regrouped at the target width, so `lista<b8> ↦ lista<u16> via le` of `[1, 2, 3, 4]` is `[513, 1027]` and `via be` is `[258, 772]`. A byte total that is not a whole number of target elements is a recoverable run-time error (message "bits list length mismatch"). Shipped on the checker and the MIR runner; every emitter refuses the width-changing form by name. The `lista<b8> ↦ tensor<E, [shape]>` row above follows the same rule (an optional no-op clause on an 8-bit element).
- `via Bits` — **retired**. A bit pattern is a `bN` value (`b8`, `b16`, `b32`, `b64`), and the one rule is: from a number, `↦` converts the value; from bits, `↦` to a same-width type reads those bits as that type. A float to its pattern is `x ↦ b32` (b16 for f16 and bf16, b64 for f64); a pattern to a float is `p ↦ f32`; a number that holds a pattern says so in one step, `u16 ↦ b16 ↦ f16`. `n ↦ f32` on a `u32` stays the value conversion. Every `via Bits` spelling is `E1359` (`conversio_via_bits_retired`), whose help names the `↦ bN` replacement.
- `W ↦ lista<b8, [N]> via be` / `… ↦ lista<b8, [N]> via le` — admitted by the checker and lowered by MIR/CLIF, for a sized numeric source `W` (`i16` / `u16` / `f16` / `bf16` at 2 bytes, `i32` / `u32` / `f32` at 4 bytes, or `i64` / `u64` / `f64` at 8 bytes) and a target `lista<b8, [N]>` whose `N` equals the source element's byte width. The `via le` / `via be` hint is required: no hint, or any other hint, is `E1393` (`numeric_to_octeti_unspecified`), and a wrong `N` is `E1394` (`octeti_endian_width_mismatch`). The row is infallible and bit-exact (including NaN payloads and `-0.0`). Unsized `signed`, 8-bit sources (write `x ↦ b8` without a clause), and unsized `lista<b8>` targets keep `numeric_to_octeti_unspecified`. For half floats the MIR interpreter declines writes (internal error). Go declines scalar encoding (`go_scalar_octeti_conversio_unsupported`); external Rust emitter support is unconfirmed. Check other targets. Register targets take the clause: `v ↦ lista<b8, [16]> via le`, `corpus[0 ‥ 16] ↦ vector<u32, [4]> via be`.
- `'A' ↦ u32 via code` / `"A" ↦ u32 via code` — shipped; the code point as a `u32` (`u32` holds every Unicode scalar); the source must be `textus[1]` or `ascii[1]`. `65 ↦ textus[1] via code` / `65 ↦ ascii[1] via code` — shipped; builds the single-scalar string for that code point, failing above U+10FFFF and on a surrogate (and above 127 for `ascii[1]`). `code` is a `via` hint like `hex`/`le`; any other hint on these targets, or a source/target type outside `{textus[1], ascii[1]}`/`u32`, is `E1351` (`code_hint_pair_mismatch`).
- `n ↦ textus` / `n ↦ ascii` / `n ↦ textus[1]` / `n ↦ ascii[1]` — a number's digits: `7 ↦ textus` = `"7"`, `7 ↦ ascii` = `"7"`, `7 ↦ ascii[1]` = `'7'`; `textus[1]` / `ascii[1]` fails outside 0–9 (`42 ↦ ascii[1]` fails, two letters).
- `textus[1] ↦ signatus` / `ascii[1] ↦ signatus` — parses the digit, failing otherwise (as `"22" ↦ signatus` parses).
- `textus[1] ↦ textus` / `ascii[1] ↦ ascii` / `ascii[1] ↦ textus` — lossless widening; never fails.
- `textus ↦ textus[1]` / `ascii ↦ ascii[1]` — exact length; fails unless the text is exactly one scalar.
- `lista<b8> ↦ textus` — UTF-8 decode; can fail. `lista<b8> ↦ ascii` — checks every byte is below 128, same bytes; can fail. `lista<b8>[i ‥ i+1] ↦ ascii` — one byte through a window (mirrors `lista<b8>[lo ‥ hi] ↦ W via be`).

Explicit integer narrowing is magnitude-checked on every backend:
`n ↦ u8` converts a value that fits unchanged, and a value out of the
target's range fails — it never wraps and never relabels. The failure takes the
error channel, or the `⊥` default when one is written. Into `modulus<W>` and
`saturatus<W>` targets `↦` reduces or clamps and cannot fail. Use `modulus<W>`
for wrapping arithmetic.

**Value clamping (`⊔` / `⊓`, `range.clamp(x)`).** `↦` converts to a target type only. Inline numeric and shaped clamping uses chained lattice extrema `x ⊔ lo ⊓ hi`, and stored-range clamping uses `range.clamp(x)` (`(lo ‥ hi).clamp(x)` for a half-open bound, `(lo … hi).clamp(x)` for a closed bound, and `wide.clamp(target)` for range-to-range clamping). Range-to-collection materialization (`lo ‥ hi ↦ lista<T>`, `lo ‥ hi ↦ tensor<T, [N]>`) stays a conversion on `↦`.

**Default channel (`⊥`):** `⊥` (U+22A5 UP TACK) supplies a value when a
conversion or a failable call fails: `fixum signatus n ← "abc" ↦ signatus ⊥ 0`,
or `fixum signatus n ← risum() ⊥ 0` when `risum` is failable. On a
conversion it is written immediately after the conversio target (`↦ T ⊥
default`) or after the value of a `↤` assignment; on a call it is written
immediately after the complete call chain (`f(x).m() ⊥ default`).

- `⊥` catches only the `⇥` error channel. It never catches `mori` or traps
  (for example integer overflow).
- The default is evaluated only on failure.
- The default must type-check as the success type `T`.
- One expression either propagates (`⇥ E`) or defaults (`⊥ v`), never both;
  `⊥ v ⇥ …` is rejected.
- `⊥` binds looser than `↦ T`: `x ↦ signatus ⊥ 0` is `(x ↦ signatus) ⊥ 0`. The
  unparenthesized default is a unary-precedence expression; parenthesize
  arithmetic, coalescing, ternary, or assignment defaults.
- `⊥` is legal on a conversion (`↦ T`, `↤`) or on a call whose last
  postfix step is a call suffix (X3): `f() ⊥ 0`, `f() ⊥ 0 + 1` parses as
  `(f() ⊥ 0) + 1` — the default binds at the same postfix tier as the
  call. After any other expression — a bare identifier, a member or
  index access, a cast (`∷`), or a second `⊥` on the same expression
  (`f() ⊥ 0 ⊥ 1`) — it is rejected (`default_requires_failable`); `⊥` is
  not a general postfix operator.
- `⊥` is an operator between a failable expression and a value. It is not the
  type-theory "never" type (that is `numquam`).
- The glyph is the same in every locale. The look-alike `⟂` (U+27C2) is
  rejected with a "did you mean `⊥`?" hint.

`⇥` only ever names an error type. The retired inline recovery `↦ T ⇥ value`
(and `↤ … ⇥ value`) is rejected with a migration diagnostic pointing at `⊥`.

Using `vel` as a conversio default is rejected with a migration diagnostic. `vel` is local nullable elimination only (`x vel y`, parameter defaults) — not logical `aut`. A parenthesized conversio result may still combine with `vel` as ordinary defaulting.

### String And Template Literals

Faber uses **delimiter semantics**: each quote form means a different source shape.
They are not interchangeable synonyms.

| Form | Type | Role |
| --- | --- | --- |
| `'...'` | `ascii` | fixed machine tokens; no `§`; no `(...)` |
| `"..."` | `textus` | short Unicode line strings; `(...)` renders |
| `«...»` | `textus` | block/multiline Unicode; `(...)` renders |
| `` `...` `` | `forma` | captured templates; `(...)` captures |
| `{ ... }` | `json` | compile-time object-rooted JSON document (`:` inside) |
| `\|...\|` | `lista<b8>` | compile-time hex bytes |
| `"..." ↦ regex` | `regex` | compiled pattern from dynamic text (conversion) |
| `regex /.../` | `regex` | inline raw pattern literal (locale regex type word) |
| `_ /.../` | `regex` | inferred inline raw pattern literal |
| `[ ... ]` | `lista<T>` | Faber list (not JSON array, not bytes) |

`§` (U+00A7) is a template hole in Unicode forms (`"`, `«`, `` ` ``).
§{label} names a hole with an identifier label; the label may repeat within
its template (see the hole rules below) and may use a keyword spelling under
the contextual law. Named holes are not available in `ascii` literals, where
`§` remains forbidden.

Hole rules (P1-P5):

- **P1, numbered holes select.** A numbered hole `§N` means argument N; the
  same number may appear any number of times and one value serves all of
  them. A template needs max(N)+1 values, so the count of holes does not
  matter, and a value past the highest number is
  `template_application_arity_mismatch`.
- **P2, no gaps.** Every number below the highest must be read by some hole.
  `"§0 and §2"` leaves argument 1 unread and is `template_hole_index_gap`,
  whether or not the value count happens to match.
- **P3, forma follows.** A backtick `forma` template obeys the same rules; its
  parameter list holds one entry per distinct position.
- **P4, a label is one position.** A repeated label reads the position its
  first occurrence was assigned, takes one value, and consumes no extra
  position (see Format-Template Application). The argument is evaluated once, however many
  holes read it.
- **P5, mixing warns.** Plain holes (an unnumbered `§`, named or not) count
  from 0 in their own order and ignore numbered holes, so `"§0 and §"("a")` is `a and a` and
  `"§ § §0"("a", "b")` is `a b a`. A literal that holds both kinds is the
  warning `W0056` (`mixed_plain_numbered_template_holes`); it names the
  argument each plain hole reads and suggests numbering every hole. The
  numbering itself does not change.

Plain `§` holes stay positional, one value each.

**Rendered templates** (`textus`): `"..."(...)` and `«...»(...)` lower to
`scriptum("...", args...)`.

**Captured templates** (`forma`): `` `...`(args) `` captures template text and
parameters without rendering. Safe for bound SQL/URL payloads; do not use
`«...»(...)` for that job.

Block `textus` uses guillemets `«...»`. The heavy quotation-mark
pair is retired (too visually close to `"` in many fonts).

`«...»` is backslash-raw: a backslash is literal text and no escape applies
inside it. Guillemets nest by balanced depth (`«a «b» c»`; `«she said «he said»↵»`
is `she said «he said»` + LF), and an unmatched inner `«` is `E0067` at that
`«`. An unbalanced `«` or `»` is written in `"..."` or through a `§` hole.

#### Escapes

Every literal form accepts exactly these escapes after a backslash, and
anything else is a compile error:

| Form | Own-delimiter escape | Shared escapes |
| --- | --- | --- |
| `"..."` | `\"` | `\\`, `\n`, `\t`, `\r`, `\u{H…}` |
| `` `...` `` | `` \` `` | `\\`, `\n`, `\t`, `\r`, `\u{H…}` |
| `'...'` | `\'` | `\\`, `\n`, `\t`, `\r`, `\u{H…}` (`≤ 7F`) |

`\u{H…}` is 1–6 hex digits naming a Unicode scalar; inside `'...'` it is
limited to `7F`. Anything else after a backslash is a compile error (LEX003
`unknown_escape` for `"..."` and backtick forms, `E1097`
(`ascii_literal_invalid_escape`) for `'...'`). The newline glyph `↵` (U+21B5)
expands to LF in `"..."` and `«...»`; `\u{21B5}` writes the glyph itself. A literal escapes its own
delimiter and not another literal's; `\0` and `\xHH` do not exist (`\u{0}`
writes NUL). A regex pattern in `"..."` doubles its backslashes
(`"\\d+" ↦ regex`).

Implementation status (2026-10-11):

- Shipped: `"..."`, `«...»` block `textus`, `'...'` → `ascii`, `` `...` `` → `forma`, `|...|` → `lista<b8>`, `{ ... }` → `json`, text/ascii `↦ regex`, and the inline regex literals `regex /.../` and `_ /.../`.

Inline block example:

```fab
sit _ tag ← «inline»
```

Multiline block example (newline after opening `«`):

```fab
sit _ blob ← «
    select id, email
    from accounts
    »
```

A `«` immediately followed by a line break strips that break and dedents: when
the closing `»` sits alone on its line, its leading horizontal whitespace is
the base indent, stripped from every interior line (blank or shorter
whitespace-only lines become empty), and the break before that closing line is
dropped. A non-empty interior line indented less than, or with other whitespace
than, the base indent is `E1915`. Text that starts on the opening line keeps its
whitespace verbatim.

Captured template example:

```fab
sit _ q ← `select * from accounts where id = §`(accountId)
```

Octeti hex literal example:

```fab
sit _ sig ← |de ad be ef|
sit _ hello ← |48 65 6c 6c 6f|
```

### Format-Template Application

String literal call syntax is the canonical source form for format-template application:

```fab
"§{greet} world"(greet: "salve")
"status: § (§)"(sample_status(), "ok")
"status: §1 (§0)"("ok", sample_status())
# Renders "her, her, her, and me".
"§0, §0, §0, and §1"("her", "me")
```

The position law counts named and anonymous holes together in order of
appearance: "§{greet} §" = `[greet: 0, anonymous: 1]`. Named labels are
erased at lowering, so "§{greet} world"(greet: "salve") lowers identically
to the positional form `"§ world"("salve")` and its canonical
`scriptum("§ world", "salve")` form.

The hole rules P1-P5 (stated with the template literal forms above) in use:

```fab
# P1: one value serves every occurrence of a number; renders "her, her, her, and me".
"§0, §0, §0, and §1"("her", "me")
# P2: rejected, template_hole_index_gap (argument 1 is never read).
"§0 and §2"("a", "b", "c")
# P4: a repeated label is one position and one value; renders "x and x".
"§{n} and §{n}"(n: "x")
# P5: accepted with W0056; the plain hole reads argument 0, so this renders "a and a".
"§0 and §"("a")
```

This lowers to the compiler's `scriptum("...", args...)` form. Use the string-template form in ordinary source; reserve `scriptum(...)` for explicit desugaring examples and compiler-facing documentation.

For `textus`, bracket indexing is Unicode-scalar based:

```fab
# Produces "§".
"Salve, §!"[7]
# Produces "hello".
"hello world"[0 ‥ 5]
# Produces "hello world".
"hello world"[0 … 10]
# Produces "ace".
"abcdef"[0 ‥ 6 per 2]
```

Text slices accept the full range form, including `per`.

For `lista<T>`, bracket indexing is a single element or an exclusive window.
A single-element index must be one integer. A window `xs[lo ‥ hi]` takes the full
range form (`‥`, `…`, and `per`), and the window is a **new list of the same
elements**: the copy is shallow, so reference-type elements are shared and
`copy` is not read as deep. The range must lie fully inside `0 ‥ length` and run
forward; otherwise the run dies. An empty window at a valid position
(`xs[0 ‥ 0]`, `xs[n ‥ n]`) is `[]`.

```fab
# Element at position i.
xs[i]
# Write element at position i.
xs[i] ← v
# Exclusive window → a new lista<T>. Fully in bounds or the run dies.
xs[lo ‥ hi]
```

The copy-out methods report on the error channel instead of trimming:
`xs.sectio(start, end)` (en `slice`) and `xs.prima(n)` (en `take`) are failable
(`⇥`; a `⊥` default or a handler takes the fault), and the fault carries the
requested bounds or count and the list length as data.

Lista bracket access is **plain**, not nullable: it returns the bare element
`T` and traps on out-of-bounds. A `tensor` bracket read is plain in the same
way. For nullable list access, use `xs.accipe(i) → T ∪ nihil` with `vel`.

For `tensor<T, Figura>`, a bracket read returns the bare element `T` and traps
on a bad index, like a list index; a literal index that is provably out of
range is a compile error. Bracket indexing is sugar over the tensor intrinsic
surface (the nullable read is the `accipe` method, not the bracket):

```fab
# trapping vector.accipe([id])
vector[id]
# vector.ponde([id], v)
vector[id] ← v
# trapping grid.accipe([r, c])
grid[[r, c]]
# grid.ponde([r, c], v)
grid[[r, c]] ← v
```

Element reads return `T` (no `vel` is needed); use the `accipe` method for a nullable
read. Rank-1 tensors accept scalar integer
indices that fit the tensor `i64` runtime boundary (`u64` is rejected).
Rank-N element access uses a list-shaped index expression such as `[[r, c]]`
or a bound `lista<integer>` value. `grid[r, c]` is not syntax; `memberSuffix`
still contains exactly one `expression` between brackets.

**Leading-axis tensor windows.** A scalar integer read of `tensor<T, [d0, d1, …]>`
yields a zero-copy `tensor<T, [d1, …]>` view, preserving symbolic extents.
Out-of-bounds literals: `E1167`; views cannot escape and freeze their root
(`E1535`/`E1537`). Host MIR passes zero-copy views, including `mut` args.
Device bindings require 16-byte alignment; kernels refuse windows.
Window `←` stores fail in semantic analysis: `E1285` for bracket windows and
`E1508` for `view`/`slice` targets. The `E1848` MIR guard is lowering-internal;
unsupported `⇇` targets are `E1849`. Rust fails closed.

For a `lista<b8>` byte string, bracket indexing is a byte or an exclusive window:

```fab
# One byte → b8. O(1). Traps on out-of-bounds.
buf[i]
# Exclusive window → lista<b8>. Fully in bounds or fail (no short slice, no pad).
buf[lo ‥ hi]
```

The index must be an integer or a range. A compile-time-provable out-of-range
index on a `|...|` literal (`|de ad be ef|[0 ‥ 5]`) is a structured reject.
Runtime out-of-bounds traps — the same trapping model as
lista bracket access, not textus short-slice. A lista `[lo ‥ hi]` is a live window
(a new list of the same elements), fully in bounds or the run dies.

A `lista<b8>` is the endian host. Parse byte windows on the buffer
(`buf[lo ‥ hi] ↦ W via be|le`). Cross to a numeric list once, for element work,
via `lista<b8> ↦ lista<u8>` (representation change only; other element
types fail closed). The reverse `lista<u8> ↦ lista<b8>` is live. Do not
detour through `valor`. Lists stay for element work, not endian windows.
Decode a whole buffer at once with `lista<b8> ↦ tensor<E, [shape]> via le|be`
(see Runtime conversion), not element by element through a list.

### Primary Expressions

Non-finite literals are contextual floating-point values: `∞` is positive
infinity and `NaN` is NaN. `NaN` is spelled identically in every locale pack
(former spellings `nonnumerus`, lowercase `nan`, and localized forms are retired
in value position with `E1819`); it is claimed only in the literal slot, so a
following `(` keeps an ordinary `NaN(...)` call and a locally bound name keeps
its binding. Their width follows a surrounding `f16`, `bf16`, `f32`, or `f64`
context when present; bare `fractus` remains unsized, and neither form has a
width suffix. A leading `-` is supplied by `unary_expr`, so `-∞` is unary
negation of `∞`, not a separate token. A `signatus` context, `inf` included,
rejects both forms (fail-closed); neither maps to an integer.

**Capture boundary (`capta`):** `capta { … }` (en `trap`) is an expression
that runs its block and reifies the error channel into a value. The block's
trailing expression is the success value `R`; the error type `T` is the error
type, or the union of error types, that can escape the body (failable calls
and `iace` payloads). The result is `trapped<R, T>`, a built-in discriminated
union with two variants: `returned`, whose field `value` holds `R`, and
`thrown`, whose field `error` holds `T`. It is read with an ordinary
`discerne` (en `match`); `R` and `T` are separate slots, so a `string`
success with a `string` error is legal, and the earlier bare-union result form
is gone. `cape` (en `catch`) is unchanged and binds the payload. `capta` claims its spelling only in expression-primary position
directly followed by `{`, so `capta(…)` calls and bare identifier uses keep
their ordinary meaning. No `cape` clause or early-success form attaches to it — those belong to `fac`.

`vacua` is a contextual empty-collection marker (identifier form, not a reserved keyword).
Use it with an explicit declared type: `fixum lista<signatus> xs ← vacua`, `fixum tensor<f32, []> t ← vacua`, or `fixum tf32[2, 3] z ← vacua` (the typed zero `tf32[2, 3] {}`).


`STRING` includes short strings delimited by `"` and block strings delimited by
`«` and `»`. `'...'` (`ascii`) and backtick
`` `...` `` (`forma`) are separate literal forms (see String And Template
Literals above).

A bare `{ ... }` now produces an object-rooted JSON document of type `json`:
`{ "name": "Alice", "age": 30, "active": true }`. Keys are quoted JSON strings
separated by `:`; values are JSON constants only. Duplicate keys are an error
(second occurrence). Ascribing to `tabula<K,V>` lowers a real constant map.
Use `↦ valor` for explicit widening to the broad dynamic carrier. Genus/variant
construction `Type { field ← expr }` uses the Faber construction-field grammar.
Construction literals do not spread: `sparge` is not a field initializer
(`Genus { sparge other }` is rejected). `sparge` stays for list literals and
call arguments. Copy-with-changes uses `Genus { … } ex source`, and labelled records take the same source suffix.

- Ratio construction uses `ratioType '{' fieldInit (',' fieldInit)* '}'` through `typedConstructor`; every field initializer is named, and the resulting fields remain accessible only by label.

### Special Expressions


`thread ordered` (la `filum ordered`) fixes reduction or scan order at any kernel tier, without binding a name, disabling term contraction, or imposing run-wide determinism. Plain loops lack a combine and cannot use it; `ordered` is otherwise an ordinary identifier.

`reducta via <op> ex source [apud [coords]] [pro key | pro [key, …]] ([filum lane] (fixum | varia) x { redde term })?` is the general reduction form. The source is one operand, a parenthesized expression, or a range with operand bounds. A following operator applies to the result: `reducta via summa ex xs + 1` is `(reducta via summa ex xs) + 1`; a compound source needs parentheses, as in `reducta via summa ex (a ⊙ b)`. A reduction ends after its body, or its source and clauses if bodyless; then source elements are terms. Reductions have no `coalesce` (`vel`) fallback clause. Grouped `maxima` / `minima` (by coordinates or data) has optional cells `tensor<T ∪ nihil, [B]>`: empty buckets are nihil; `vel singula v` fills them in the same pass (ruling 2026-11-16). A destination that cannot hold nihil without that fill is `reducta_group_cells_may_be_empty`. A grouped `argmaxima` / `argminima` over one source axis returns one index per bucket, `tensor<signatus ∪ nihil, [B]>`; ties keep the lowest source index, and empty buckets are nihil unless `vel singula v` fills them in the same pass. Multi-axis grouped arg-extrema remain refused by name. Over a source not proven non-empty an extremum is optional; a following `vel v` is the ordinary operator on that result, and `v` is used only for an empty source (ruling 2026-11-12): `reducta via maxima ex xs vel 0.0`. `via` is mandatory and selects exactly one of `summa`, `factum`, `maxima`, `minima`, `argmaxima`, `argminima`, `omnia`, `quilibet`, `numeratio`, or `prima`. Operators use their locale pack method spelling, or keyword spelling if no method row exists. The word is claimed only after `via`; elsewhere it remains an identifier. List folds such as `xs.reducta(f)` (en `xs.reduce(f)`) are unchanged.

A head may join several sources in lockstep with `with` (la `cum`): `reduce via sum from a with b let x with y { return x * y }` walks both sources together and binds one name per source. `with` directly after a source joins another source; other operators apply to the reduction's result. The old `and` (la `et`) join is retired and reported as `E0194:lockstep_and_retired`. Parenthesize a reduction result before boolean conjunction: `(reduce via all from flags) and ready`. A lockstep head requires a body and exactly one binder per source (`reducta_lockstep_requires_body`, `reducta_lockstep_binder_arity`); the binder count is checked against the source count, so one source with several binders is refused the same way. Written ranges parse in a lockstep reduction head; lockstep with `per` is refused (`reducta_lockstep_group_refused`) and rank-2 lockstep tensor paths admit `thread lane`. A comma clause in a reduce head is refused (`reducta_comma_clause`). Tensor/matrix lockstep heads desugar on compiling routes. Remaining heads are refused by name (`E0734 reducta_lockstep_unsupported`), except on Haskell when all sources are ranges, with a binding and body and no coordinates, grouping or `thread`, on C when a range leads or joins the head, with at most the shared walk coordinate and no grouping, `thread` or custom identity, over one of `sum`, `product`, `count`, `all`, `any`, `max`, `min` or `first` (the emitter further rejects Magnus (`inf`) range carriers and requires integer elements for list or tensor companions; qualification alone does not guarantee emission), and on COBOL when all sources are plain integer ranges, with a binding, one binder per source, a single-term body, no coordinates, grouping, `thread`, filter or mutable binder, and a supported operator and result cells: `sum`, `product`, `count`, `all`, `any`, `max`, `min` or `first` over integer cells (`bivalens` for `all`/`any`; optional trapping integer cells for `max`/`min`/`first`, which take no `coalesce` (`vel`) identity).

Carried-state reduction is a separate form: `reduce from xs at [i] carry initial as total let item { … }` (la `reducta ex xs apud [i] fer initial ut total sit item { … }`). It folds each iterated value into the preceding accumulator, starting with `initial`; clause modes, lockstep `with` (`cum`), nested comma clauses, range modes, and coordinate names follow the `for` head, and binders must mirror the source grouping. Written binders open with `let` or `mut` (`sit` or `varia`); omitting the binder series entirely discards all source values, and `?` discards a single slot. `per` and `thread` are refused (`reducta_carry_group_refused`, `reducta_carry_filum_refused`); an unparenthesized trailing `coalesce` is also refused, while a parenthesized carried reduction may be coalesced. `stop` (la `siste`) is a statement only at a statement boundary inside the carried body, including an `ergo` body; elsewhere both words remain ordinary names. A carried record field whose type is an unbounded list or a list range without an upper bound is refused with `E1835` (`reducta_carry_unbounded_trace`); use a finite maximum for a trace field.

Sources are shaped tensors, matrices, written ranges, or spaces; lists keep their methods. Space sources bind a whole point with `sit p` or ordered axis values with `sit [x, y]`; `apud [coords]` names positions rather than axis values. Host MIR executes ungrouped space sum, product, min, max, count, all, any, and first; grouped, arg-extremum, and device space reductions remain pending. `apud [coords]` optionally binds one integer per axis. A binder followed by a block or `∴` claims a body, not a following declaration such as `fixum signatus x ← 1`. Bodies must be pure and yield one `redde` term per element. Written-range `numeratio` requires a body unless the range has an implied zero start (`reducta_range_source_requires_body`). `filum lane` requires a body and kernel context; only sum is implemented, other operators fail closed by name. Without `filum`, iteration is sequential: row-major for shaped sources, iteration order for ranges. Width policies apply at stores or conversions, not inside a reduction expression.

| Operators | Term | Result | Empty source |
| --- | --- | --- | --- |
| `summa` | numeric scalar | integer terms use the signed or unsigned 64-bit cap by the range rule outside device functions; otherwise the term type | identity `0` |
| `factum` | numeric scalar | term type | identity `1` |
| `maxima`, `minima` | numeric scalar | `T` when statically non-empty; otherwise `T ∪ nihil` | `nihil` |
| `argmaxima`, `argminima` | numeric scalar | rank-one coordinate `signatus`; higher-rank `iuncta<signatus, …>` with one coordinate per axis; `∪ nihil` unless statically non-empty | `nihil` |
| `omnia`, `quilibet` | `bivalens` | `bivalens` | `verum`, `falsum` |
| `numeratio` | `bivalens` | `signatus`, the number of true terms | `0` |
| `prima` | `bivalens` predicate, required body | the first element whose predicate holds: `T ∪ nihil`, always optional | `nihil` |

`prima` (en `first`) takes a required body that is the predicate over the element and yields the first element in row-major order for which it holds, or `nihil` for an empty source or no match. Evaluation is total: the predicate runs on every element, including those after the first match, and a predicate error is never turned into `nihil`. It takes no `pro` group (`reducta_group_op_unsupported`) and no fallback clause, and a written range is also admitted, with its binder as the selected member; first-match over lists is not a reduction source. A written-range `prima` requires a body (`reducta_range_source_requires_body`). `prima` is the one reduction operator whose result is always optional, even over a statically non-empty source. On `@ radix lane "air"` it is admitted over a statically bounded source only (`reducta_first_unbounded_source`), forward-only: it never becomes an AIR tensor op, so reverse AD stays closed.

**List predicate methods.** `xs.all(pred)`, `xs.any(pred)` and `xs.find(pred)` (la `omnia`, `quilibet`, `reperta`) are list methods that take a closure, not reduction operators. They evaluate the predicate left to right in list order, once per element, and stop at the first decisive element: the first false for `all`, the first true for `any`, the first true for `find`. No element after the decisive one is visited, so a predicate side effect or error after it never runs; this is the opposite of the tensor `reduce via first`, which runs the predicate on every element. `all` is `true` and `any` is `false` for an empty list. `find` returns `T ∪ none` (la `T ∪ nihil`): the first element for which the predicate holds, or `none` when no element matches or the list is empty. The result stays optional even for a bounded list whose minimum size is at least one, because a match is not guaranteed. `xs.first()` (la `primus`) is unchanged, and `find` on a regex (la `inventa`) is a different method found by the receiver type.

**List search and insertion index.** `xs.bisect(value)` (la `biseca`) returns the insertion index that keeps a sorted list ordered: the first position whose element is not less than `value` (lower bound). `xs.bisect<via upper>(value)` (la `biseca<via superior>`) returns the first position whose element is greater than `value` (upper bound). Both return a non-negative `signed`, including `0` for a value below every element and the list length for a value above every element, and both leave the receiver unchanged. The direction word is `inferior` by default and `superior` for the upper bound; the receiver and the value are each evaluated once, and the element type must be orderable (the same contract as sorting, `E1064` otherwise). `xs.position(pred)` (la `positio`) is the index twin of `find`: it evaluates the predicate left to right once per element, stops at the first true, and returns that index as `signed ∪ none` (la `signatus ∪ nihil`), or `none` on no match or an empty list. Both methods run on the MIR runner and the Rust emitter.

**Checked list mutation.** `xs.insert(i, value)` (la `insere`) inserts into a mutable list at `0 ≤ i ≤ length`; `xs.swap(i, j)` (la `commuta`) exchanges two elements at `0 ≤ i, j < length`. A bad method index reports through the error channel and leaves the list unchanged. Receiver access is evaluated first, then arguments once from left to right; insertion evaluates its value even if its index is invalid. Bounded and maximum-capacity carriers remain refused. Rust and host MIR support unbounded list places rooted in a local with list/map-index or field projections and asserted local receivers. Other receiver shapes, some inserted-value conversions, and bounded carriers remain not yet supported.

**Sized tensor window.** `t.slice<size N>(off)` (la `t.sectio<magnitudo N>(off)`)
borrows `tensor<T, [N, d1, …]>` from shape `[d0, d1, …]` at integer offset
`off` on the leading axis, trapping on bounds failure. The size is literal or forwarded (`E1254` for runtime, `E1255` if
missing). The receiver needs a resolved nonempty shape, possibly symbolic
(`E1846`). Host MIR/Cranelift lowers a zero-copy view (`E1847` elsewhere).
Kernels refuse windows; two-argument slice is unchanged.

**Sized byte view.** `raw.slice<size N>(off)` (la `raw.sectio<magnitudo N>(off)`) on a `lista<b8>` receiver is a checked, read-only, source-bound zero-copy view of exactly `N` bytes starting at `off`. `N` must be a literal or a forwarded `size` parameter; a run-time size is refused (`E1254 slice_view_size_not_static`), a missing size is `E1255 slice_view_size_required`, and a non-byte receiver is `E1253 slice_view_requires_byte_list`. The result is a read-only `ref list<b8, [N]>` view: writing or moving `raw` while the view is live is refused by the ordinary view-borrow rules, and a view rooted in local storage cannot be returned or otherwise escape its source (`E1539 ref_view_escape_return` for a return). A `ref` return rooted in a `ref` parameter remains subject to the caller’s borrow rules. Failure is the `slice` alternate exit (`⇥` / `⊥`), with one overflow-safe check `0 ≤ off ≤ len`, `N ≤ len - off` (`len`: visible length). Nested views are checked against their parent’s visible length. A failure reports `slice_view_out_of_range off end len`, with `end` the saturating sum of `off` and `N`. The two-argument `slice(lo, hi)` / `sectio(lo, hi)` copy-out contract is unchanged. The Rust target emits a slice borrow of the receiver's bytes and the MIR/CLIF target uses a borrowed carrier over the same storage (no list allocation or copy); conversions compose directly, as in `raw.slice<size 4>(off) ↦ u32 via le`.

**List join.** `xs.extend(ys)` (la `extende`) appends every element of the list `ys` to `xs`, in `ys` order, in place, and yields nothing. `ys` is a list of the receiver's element type: a plain `lista<T>`, or a fixed-capacity or length-ranged list of `T`; a bounded byte buffer `lista<b8, [N]>` joins a `lista<b8>`, which is how per-element sized encodes (`x ↦ lista<b8, [4]> via le`) are chained into one byte string. The receiver changes, so it must be `mut`; the argument is only read, and its length is read once before the first element is appended, so `xs.extend(xs)` appends the original elements exactly once. The receiver must be a plain `lista<T>`: a bounded or length-ranged receiver is refused (`E1135 extend_requires_plain_list`), a push past capacity is the `appende` failure on `⇥`. Inside a loop over `xs`, `xs.extend(…)` is the same shape change as `xs.append(…)` (`loop_collection_shape_change`). The Swift and Python targets decline it by name.

For arg-extrema, ties choose the lowest coordinate in row-major order. A NaN never wins while a number participates; an all-NaN source keeps its first coordinate. Runner sum and product visit terms sequentially in row-major order. Device reassociation and its numeric tolerance belong to the device contract, not this grammar.

`pro key` or `pro [key, …]` groups terms into a new result tensor; it does not mutate the source or key tensor. A bare key is one key, while the bracketed form requires a non-empty expression list, with one key per axis of the result. One key (`pro k` or `pro [k]`) keeps the rank-one result `tensor<R, [K]>`; a bracketed list of N keys gives a result of rank N, `tensor<R, [K0, …, KN-1]>`, where `R` is the operator's result type. Each key is evaluated per element with the coordinates in scope and must be integral. The bucket extents come from the expected result type, so the key count must equal its rank (`reducta_group_rank_mismatch`), and a term lands in the row-major bucket its keys name. A multi-key list must be written as a literal `[k0, k1, …]` of plain keys: a key list held in a tensor or list value, an empty list, or a list with a spread element is refused (`reducta_group_keys_not_literal`). Inside the list a key is one scalar expression: `ka[i, j]` is `PARSE001` and `ka[i][j]` on a rank-two key tensor first reads a rank-one view; read one rank-one key tensor per key instead, as in `pro [rows[i], cols[i]]`. A key outside its own extent uses the existing tensor-write failure. Grouped `summa`, `factum`, `numeratio`, `omnia`, and `quilibet` have empty-bucket identities. Grouped `argmaxima` and `argminima` return the winning source coordinate for each bucket; only one reduced source axis is admitted, so a result with multiple coordinates remains refused by name. For a space source, the keys must directly name all but one positional coordinate; the result is that remaining zero-based position, not a point or a compact member ordinal. Excluded points cannot win, ties keep the lowest remaining position, and an empty bucket yields `nihil` unless `vel singula` supplies a value. The Rust, TypeScript, and Go targets emit the multi-key group and the MIR runner runs it; no other target is claimed for it here.

The axis sugar `t.summa(axis n)` (en `t.sum(axis n)`) on a tensor of literal rank 2 to 8 is the grouped sum whose key list is the coordinates other than `n`, in order. `n` is a compile-time constant in `0..rank`, and the result is the receiver shape with axis `n` removed. `t.argmaxima(axis n)` and `t.argminima(axis n)` use the same grouped coordinates and return the winning index along axis `n`, with optional cells for empty buckets; more than one reduced axis is refused.

`t.logsumexp(axis k)` has the same spelling in English and Latin. It takes an `f32` tensor of static shape and one compile-time integer axis `0 <= k < rank(t)`. It computes stable log-sum-exp over that axis and removes exactly that dimension, preserving the order of the others: `[2, 3, 4]` reduced on `axis 1` becomes `[2, 4]`. The reverse rule multiplies the upstream value for each reduced coordinate by the softmax over its original axis slice.

The old `summa ex`, `maxima ex`, and `minima ex` forms (English `sum from`, `max from`, and `min from`) are retired. The parser reports `PARSE010` for them. Use `reducta via summa`, `reducta via maxima`, or `reducta via minima`; the operator words remain ordinary identifiers outside the `via` clause.

The tensor method `.mean()` is not a reduction operator and has no `via` form. It is sugar over the sum reduction: `t.mean()` is `t.summa() / count`, where `count` is the element count of `t` (en `t.mean()` is `t.sum() / count`). The grouped form `t.mean(axis n)` is the grouped sum divided by the grouped count, elementwise. A mean is not a true reduction (two partial means do not combine; sums and counts do), so the reduction operator set stays the set of real reductions. An empty source is `0 / 0`, which follows the float rules and is not-a-number (NaN); it is not a no-value result and has no fallback.

`ordinata via <direction> (ex | de) source [(fixum | varia) x { redde key }]` is the sort expression (en `sort via asc from xs`). `via` is mandatory and selects `ascendens` or `descendens` (en `asc`, `desc`). `ex` (en `from`) orders a list, a set, or a map's values; `de` (en `ref`) orders a map's keys. The optional reduce-form body returns the key; otherwise source elements are keys. A selector may return a nonempty bracket tuple key, e.g. `redde [x.a, x.b]` (en `return [x.a, x.b]`); components recursively contain numbers, text, bools, or bracket tuples. Keys compare lexicographically; equal keys retain source order. Brackets mean tuples only in selector returns; ordinary lists remain lists and parenthesized comma tuples are not sort keys. Sort returns a new list without changing the source. `ordinata`, `ascendens`, and `descendens` are claimed only in their slots and remain ordinary identifiers elsewhere; the list method `.ordina()` (en `.sort()`) is unchanged. The checker reports `sort_source_unordered` for a source without natural order (e.g. a nested list without a key), `sort_source_not_collection` for a non-collection, `sort_ref_requires_map` for a list or set under `de`/`ref`, `sort_tensor_unsupported` for a tensor, `sort_key_unordered` for an unordered key, and `sort_body_requires_redde` for a body without `redde`; a map under `de`/`ref` yields its keys as `lista<K>`, a map or set under `ex`/`from` its values; the list method `.sorted(key)` is retired (`sorted_key_retired`) in favour of this expression. It runs on the MIR runner and on the Rust, Go, TypeScript, Swift, LLVM, Wasm and Python emitters.

`scriptum` and `lege`/`lineam` are builtin claims that resolve to a user binding
when the surface spelling is bound in scope (parameter, local, function, or any
in-scope definition); otherwise they are the builtin. The same binding-wins rule
applies to `scriptum`'s paren-claimed form and to the `vacua` empty-collection
marker: builtin claims are defaults, not reservations.

Parenthesized variant calls `Variant(...)` and `Union.Variant(...)` are rejected (`E1881`); construct variants with `finge Variant { field ← value } ∷ Union` (en `variant`). Ordinary function calls are unaffected.

`finge` variant construction accepts a qualified variant path
(`finge pkg.Bonum { … }`), so an imported union's variants construct through
the import alias, and the `∷` cast is a full type annotation
(`∷ pkg.Exitus`) exactly as the general postfix ascription (uvf-u3). A `{` right after a `finge` path always opens its field list (empty braces are legal), so a `finge` condition or scrutinee cannot be directly followed by a block: `si finge A { … }` is a parse error, and `si (finge A) { … }` is the parenthesized form.

`∷` remains the general postfix ascription in `cast`. Rendered text templates
(`STRING '(' argumentList ')'`) and captured `forma` templates
(`BACKTICK_STRING '(' argumentList ')'`) use the ordinary call suffix.

The inline regex literal is the locale regex type word or `_` plus `/pattern/`.
Bare `/pattern/` is illegal: the lexer checks only the immediately preceding
emitted token without skipping trivia (and rejects `.regex`), so a newline or
`#` comment between `regex`/`_` and `/` stops regex lexing and leaves `/` as
division (or a C-comment error); write `(regex) / 2` to divide a `regex`
binding. Bodies run raw to the next unescaped `/` on the same line (`\/` is the
only escape, including inside `[…]`; `//` is rejected; use inline `(?i)` flags).
Patterns pass unchecked to the target engine; `"…" ↦ regex` and `ascii ↦ regex`
remain runtime conversions.

---

## Patterns


---

## Diagnostics


The scribe family (`nota`/`vide`/`mone`/`scribe` — en `print`/`debug`/`warn`/`write`)
claims the statement-initial position only when **not** immediately followed by
`(`. `nota expr` is the output statement; a statement-initial `nota(...)` is an
expression statement whose callee is the identifier `nota` — a user function
call, never the intrinsic.

- `nota` = neutral diagnostic note, `vide` = debug/inspect, `mone` = warn
- Output channel per level, the same on every target: `nota` (en `print`) and `scribe` (en `write`) write standard output; `vide` (en `debug`) and `mone` (en `warn`) write standard error, so standard output carries only the program's normal output
- `scribe` is a diagnostic channel spelling; use current stdlib methods for real output

### Comments

Faber accepts line comments from `#` through the end of the line. A line-start
comment (after optional ASCII spaces or tabs) attaches forward as
`leading_trivia` to the next statement or declaration. An end-of-line comment
is also accepted after code only when the code on that same line completes a
statement or declaration, or ends at `{` opening a block. It attaches as
trailing trivia to the completed statement/declaration or to the block opener;
a comment after `}` belongs to the statement or declaration that closes the
block. A comment inside a multi-line unfinished expression, or after an
operator that leaves the expression unfinished, is refused with
`LEX007:inline_hash_after_code`: “# comments may end a line that ends a
statement or opens a block.”

Placement shorthand (comments are trivia, not grammar tokens):

```ebnf
line-comment = '#' *(non-newline)
inline-placement = line-start | complete-statement line-comment | block-opener line-comment
```

`#` inside string literals, `ascii` literals, `forma` templates, and other
delimited literals is **not** a comment.

---

## Entry Points


- `incipit` declares the program entry point; adding `fiet` after any `argumenta`
  clause marks it asynchronous (`incipit fiet { }`, `incipit argumenta args fiet { }`).
- `argumenta` binds parsed command-line arguments; `fiet` marks the entry asynchronous;
  `exitus` supplies the process exit expression. Their order is fixed by `entryHeader`:
  arguments, then async, then exit. An entry refuses `fiunt` by name: it completes once
  rather than streaming.
- Raw entry arguments never include the program name, on every target: `args[0]` is the first argument the program was given.

Suite hooks order `omnia` before `fiet` (`praepara omnia fiet { }`), and a hook refuses
`fiunt` by name for the same reason: it completes once rather than streaming.

---

## Testing

`proba` modifiers include `erratur` (en `expect_failure`): the case passes when
its body produces a failure captured by the test runner, including a failed
assertion or a runtime fault/trap; it fails if the body completes cleanly. A
wall-clock timeout, step-budget exhaustion or blocked/capability outcome does
not satisfy `erratur`, because it does not establish that the body failed. With
`repete N`, every run must satisfy `erratur`. The other modifiers are `omitte`,
`futurum`, `solum`, `solum_in`, `tag`, `temporis`, `metior`, `repete`, and
`fragilis`. `repete N` runs the case N times and passes only if every run
satisfies the case's expectations; it does not retry until a pass. `fragilis N`
is rejected by `faber test` because flaky retries are not executed, so the case
body does not run. The counts of `temporis`, `repete` and `fragilis` are
non-negative integer literals; a float is `test_modifier_integer`.

---

## CLI Framework

CLI metadata uses the ordinary reachable `annotation* statementCore` grammar.
The promoted `cli`, `imperium`, `optio`, and `operandus` families validate their
own named-field schemas after parsing.

Faber supports building CLI applications with automatic argument parsing and help generation.

### CLI Entry Point

```fab
@ cli "faber"
@ optio verbose longum "verbose" typus bivalens
incipit argumenta args {
    # CLI framework automatically parses arguments
}
```

### CLI Options and Arguments

```fab
@ imperium "deploy"
@ optio target brevis "t" longum "target" typus textus descriptio "Deployment target"
@ optio verbose brevis "v" longum "verbose" typus bivalens descriptio "Enable verbose output"
@ operandus textus file descriptio "File to deploy"
functio deploy() argumenta args {
    # Arguments automatically parsed and passed
}
```

---

## Capability Calls

Expression-form `ad` is the only supported `ad` surface. Legacy typed
`ad "route" (args) → T { }` and statement-level stream blocks
`ad 'route' { meus/tuus … }` are rejected at parse time.

The active `adExpr` production is defined under **Primary Expressions**. Its
ordinary postfix `conversio` materializes the resulting conversation handle.

- Route: `ASCII_STRING` (`'solum:lege'`), not double-quoted `STRING`.
- Opener: optional single `expression` → Request `data` as `valor`.
- **Expression `ad`**: blockless; evaluates to a `sermo` conversation handle.
  Use postfix `↦ T` (materialization), assign to `sermo`, or open live directional
  views: `s.meus<T>()` (outbound `da` / `fini`) and `s.tuus<T>()` (inbound
  `accipe` / `cursor` / `exhauri` / `fini`). Iterate inbound content frames with
  `s.tuus<T>().cursor()`, not direct `itera ex s.tuus<T>()`.
- **Removed (parse error):** legacy typed `ad "route"` and block `meus`/`tuus` arms.
- Types: compiler-owned `scrinium`, `status`; opaque `sermo` conversation handle.
- English reader spellings: `sermo` is `channel`, `scrinium` is `frame`, and
  the views `meus<T>` / `tuus<T>` are `send<T>` / `receive<T>` (`s.send<T>()`,
  `s.receive<T>()`), and the view methods `fini` / `accipe` / `cursor` /
  `exhauri` are `finish` / `get` / `iterator` / `drain` (`da` keeps its
  spelling). An en file
  uses the English spellings only; the Latin ones are `unknown_method` there, and
  a `la` file uses the Latin ones only.
- `sermo ↦ T` materializes inbound frames into one value of type `T` using
  the type-directed collector for `T`.
- **`sermo<O, R>`.** A conversation carries its types: `O` is
  what the caller sends (the opener; `nihil` when the call sends none) and
  `R` is each item frame back. `sermo` (en `channel`) takes zero or exactly
  two type arguments — bare `sermo` means `sermo<valor, valor>`, the same
  rule as bare `signatus` meaning `i64` (any other argument count is
  `sermo_arity`). For a route served by a Faber `@ responsum` handler visible to the
  caller's module (its own handlers plus its imports), the compiler fills
  `O`/`R` from that handler's own signature — its one parameter (or `nihil`)
  and its item type; every other route (a host route, or a handler outside
  that visibility) keeps bare `sermo`. `s.tuus<T>()`, `s.meus<T>()`, and
  postfix `↦ T` are checked against, or infer, `O`/`R`. `sermo<O, R>` assigns
  to bare `sermo`; the reverse is an error. The type arguments are
  compile-time only — the wire is unchanged, and frames still carry loose
  data.

**Concurrency is conversations.** Concurrent work is an `ad` conversation with
a route. There is no separate spawn, thread, or lock primitive family.
Handlers that share nothing and exchange only frames are free of data races by
construction.

Every `ad` pays the conversation cost. It goes through the router with frames,
even when both ends are local; there is no hidden fast path. The light path is
an ordinary function call, and a swappable light path is a contract passed as a
parameter.

`ad` is the effect boundary. Effects reach the outside world through `ad`
conversations, which stay portable across backends.

`@ responsum` on a function is the compiler-owned serving half of `ad`: it
lets Faber code answer a route. `@ responsum 'prefix:name'` (en `@ answer`;
the route expression itself stays en `call`) on a top-level,
non-generic, bodied `functio` serves that route. A pack that owns no
`responsum` row (Latin) keeps the route-opener spelling la `ad` in the
annotation slot instead.

- Routes are exact: `prefix:name` or `prefix/name`. Pattern routes are deferred.
- The annotation must be followed — directly, or after further stacked annotations — by a `functio`; before any other declaration it is a parse error (`answer_annotation_requires_functio`), and it is never a `genus` member, `discretio` field or `implendum` method annotation.
- The handler takes zero or one parameter; the one parameter is the opener
  value of the calling `ad`.
- A handler serves one route. Reserved prefixes (such as `runtime:`) and
  builtin routes cannot be served.
- Routes form one program-wide static table built from every module in the
  program, including imported libraries. Two definitions of the same route are
  a compile error.
- Parsing, checking, and the route table exist today; serving is implemented
  on Rust, Go, TypeScript, and the MIR runner.

Web, HTTP, and framework routing stay libraries (see Annotations).

---

## Collection Operations

The former `ab` collection pipeline DSL is retired. Collection filtering,
slicing, and aggregation are expressed through ordinary
`textus`/`lista`/`tabula`/`copia` methods and closures instead of a
grammar-level query expression. `textus`, `signatus`, `fractus`, `lista<T>`,
`tabula<K,V>`, and `copia<T>` are compiler-owned core types; their method
surfaces are not Norma declarations.

`prima` and `ultima` are ordinary method names, not transform keywords.

`ordina[<via ascendens | descendens>](key)` (en `.sort[<via asc | desc>](key)`)
sorts a `lista` in place by a key selector. The zero-argument forms
`ordina[<via ascendens | descendens>]()` and `ordinata[<via ascendens | descendens>]()`
(en `.sort()` / `.sorted()`) sort by the element's natural order; `ordinata`
returns a new list and leaves the receiver untouched. The direction policy
generic defaults to `ascendens` (en `asc`), accepts only the active pack's
direction words (no glyph sugar; invalid words report
`E1220 ordina_policy_invalid`), and forwards through an enclosing `<via Dir>`
policy parameter whose domain is a subset of those direction words. These sorts
are **stable** in both directions, and coexist with the allocating
`ordinata via ascendens | descendens ex xs` expression. The key selector's
result must be a number or `textus`; other key types are rejected.
`ordinata[<via ...>](key)` is retired (`E1259 sorted_key_retired`); use the
keyed `ordinata via ascendens ex xs sit x { redde key }` expression for a copy.

List `argsort` / `topk`: `<via asc | desc>`, defaults asc / desc; stable. Topk yields values, indices; clamps length, rejects negatives.

Tensor `argsort` / `topk<size K>`: same directions/defaults; `(axis k)` required above rank 1, else axis 0. NaNs last; lower index wins ties. Argsort: same-shape `u32` indices. Topk: `[values, u32 indices]`, extent `K`; `0 <= K <= extent`, `extent - 1 <= u32::MAX`; word-only `via` after `size K`.

`ex` is used for iteration (`itera ex items sit x`) and imports (`importa ex "path"`).

### Iteration coordinates (`apud`)

The optional `apud` coordinate clause names the index a loop is walking. The
en reader spelling is "at": `itera ex grid apud [r, c]` reads as iterating
`grid` at coordinates `[r, c]`.

- **`lista`**: one name binds the element's position
  (`itera ex items apud [i] sit v`).
- **`tabula`**: one name binds the entry's key
  (`itera ex m apud [k] sit v`); a composite-key
  `tabula<iuncta<K1, …, Kn>, V>` takes N names, one per part of the `iuncta`
  key, in declared part order.
- **Tensor / matrix**: as before — one name per axis, first name = outermost
  axis, and later names walk successively inner axes; arity must equal rank
  (fewer or more names is a structured reject).
- **`spatium` (planned)**: `apud [i, j]` names coordinate indices when walking a
  space (`itera ex Patches apud [i, j] sit p`), while `sit p` and `sit [e, c]`
  bind the point value or destructured axis coordinates.
- **No index surface, no `apud`.** `copia`, cursors, generators, `textus`, and
  `sparsa` have no index to name; `apud` on any of them is a structured
  reject (`itera_apud_requires_indexed_iterable`), not a silent no-op.
- **`apud` requires `ex`.** The coordinate clause is only valid on `itera ex`
  (element iteration); `itera ab` range loops and `itera de` reject it.
- The coordinate names are immutable index bindings scoped to the loop body,
  distinct from the element binder that follows the clause.
- **`filum` directive/stores (FLD K2).** The `filum lane` or `filum group` directive
  follows `apud` (optional) and precedes mutability; only there is it a
  clause, and it binds no name. Both directive words are exact spellings in
  every reader locale and remain ordinary identifiers elsewhere; any other
  word after `filum` is `thread_mode_unknown`. The parser and named refusals
  for `filum group` are not implemented yet. For `filum lane`, at
  depth one, stores may permute every bare lane binder exactly once
  (`o[[p, i]]` for `[i, p]`) if destination extents are identical size terms
  under that permutation. All other accesses use it. This proves a bijection;
  arithmetic, extra coordinates, mismatched extents and nested lane
  permutations remain refused. Existing own-row stores are unchanged.

**Composite-key index.** The same bracket-list shape indexes a
composite key outside a loop, too: on a `tabula<iuncta<K1, …, Kn>, V>`,
`m[[k1, …, kn]]` reads or writes the entry keyed by that `iuncta` — an
ordinary index expression, not a distinct production. A bracket list of the
wrong part count or part type falls through to the ordinary map-index
type-mismatch report.

**Hashable keys and elements.** A `tabula` key or `copia` element must
be hashable: no `fractus` of any width (NaN breaks equality; ±0 hash apart on
some targets), no mutable collection (`lista`, `tabula`, `copia`, and the
other reference collections), no `valor`/`json`/`regex`. `iuncta`, `genus`,
and `discretio` keys/elements are hashable when every part is. A non-hashable
map key is `tabula_key_not_hashable`; a non-hashable set element is
`copia_element_not_hashable`. See Loops for map/set iteration order.

---

## Fac Block


- `fac { ... }` is the explicit `do` block and executes its body once.
- `cape` is an attachment shared by several structured forms, not a semantic mode owned by `fac`. A plain `fac` is often used when an otherwise unattached block needs a local handler: `fac { ... } cape err { ... }`.
- After `fac`, at most one runtime modifier (`gregatim`, legacy `omnia`, `machina`, or `idonea`) and each discipline modifier (`purus`, `immutata`, `generis`; en `pure`, `readonly`, `static`) may appear in any order. Repeating a discipline or specifying a second runtime modifier is `E0363`. Re-emission orders the runtime word first, then `purus immutata generis`. `gregatim` and `omnia` defer recoverable kernel errors; the legacy spelling is preserved. The words are contextual.
- Disciplines accumulate monotonically in nested blocks. They apply to the body, not the `cape` handler. There is no `do free` or `static async`.
- `fac idonea` grants device-eligibility permission during active execution of its body and synchronous callees. It retains regular `fac` fault timing and restores surrounding permission on exit. Closure creation captures no permission; a closure body containing its own `fac idonea` activates permission when executed.
- In runner/device execution, `fac gregatim { ... } cape err { ... }` and legacy `fac omnia { ... } cape err { ... }` defer per-call delivery of recoverable errors from dispatched failable kernels to that handled block's owning handler. A host read that synchronizes device data can deliver an error before block exit; generated checks and block/loop delivery points can also observe it. This is not universal fault capture: fatal device faults are not made catchable, and other executors do not use the runner's device-delivery markers.
- `fac machina { ... }` (en `do device`) is a checked device-resident region. Its defined model is the surface of a private kernel-of-kernels function called once under `fac gregatim` or `fac omnia` (gpu-reset rule 12.7: a kernel body may be split into sequential launches at whole-grid dependencies); V0 checks this model but does not synthesize that expansion. Inside the block the existing kernel legality applies to everything between launches: a host call is `nucleum_host_call`, a host effect `nucleum_host_effect`, a host-typed capture `nucleum_host_type`, a handler `nucleum_recovery`, and ordinary `itera` loops are unchanged. An `itera` guard inside the region may depend on device state: the CPU device admits this device-side control, while targets without it report `nucleum_loop_control_not_built`. Captures are classified by writes (a captured `in` scalar or genus is device state). The block's own `cape` stays outside it and receives recoverable kernel errors through the handled-block delivery mechanism, which may observe them before block exit; the block remains a one-shot breakable scope. These are refused by name: a nested `fac machina` (`fac_machina_nested`), a `redde` / `rumpe` / `perge` leaving the block (`nucleum_block_exit_crosses_boundary`), a direct `filum` loop or `reducta` outside any kernel call (`nucleum_region_lane_loop_not_built`), a tensor allocation inside (`nucleum_region_alloc_not_built`), and a condition, bound, scalar store or kernel scalar argument that reads a value computed on the device other than an iteration guard (`nucleum_region_device_read_not_built`), or a device-dependent iteration guard on a target without device-side loop control (`nucleum_loop_control_not_built`). `faber check --device` prints each region's inputs, in-outs, launches per iteration and its host-sync count. In V0 the region is checked, not compiled differently: it lowers exactly as `fac omnia`, so every device route is unchanged.

---

## Admitted, Not Shipped

These are ruled or admitted for the language and are **not fully accepted by
the compiler today**. A production may appear in the grammar before its parser,
typing, and lowering work is complete; each row records that state.

| Construct | State |
| --------- | ----- |
| Superscript powers `x²`, `r⁻¹` | parsed as dedicated postfix `SuperscriptPowerExpr` (lowered to unspellable `__faber_glyph_power:direct`) and preserved on round-trip formatting; direct numeric superscripts expose no alternate failure channel and trap on genuine runtime failure while `.power(n)` retains its receiver failure contract |
| Multi-subject `discerne` lowering | parses and is coverage-checked; lowered only by the Rust emitter |
| Run-time capacities for bounded strings and collections | target-dependent; consult the target capability matrix for support |
| Computational spaces and typed points (`spatium`, `punctum<S>`, `space_expr`) | planned (`@status planned` in grammar; parser AST and lowering follow separately) |

---

## Target Support

Target support is **not** part of the grammar — this file defines only the
language. For which grammar each compilation target lowers, and the runtime
policy around it, see:

- [`EBNF_MATRIX.md`](EBNF_MATRIX.md) — generated grammar×target lowerability matrix (the official rows).
- [Target matrix](https://faberlang.org/en-US/toolchain/target-matrix.html) on the documentation site — runtime/contract policy (erase/warn/defer), pipeline routing, per-target contracts.

**Conditional compilation is package-granular.** A package's `faber.toml`
declares its target or targets (`[build] target = "ts"`, or
`targets = ["rust", "ts"]`). There are no conditionals inside a package: no
`#if`, no in-body `cfg`, and no per-file target selection.

A multi-target package stays target-neutral. Its per-target parts live in the
per-target manifest sections (`[target.ts]`). Code that needs a genuinely
different implementation per target is split into separate packages, and the
consumer chooses one.

Feature flags (`@ feature`, `[features]`) belong to the visibility model and
are unchanged. `@ nondum` stays the marker for "not implemented on this target
yet"; on a top-level `functio` with no `TARGET` it marks a function that is not
implemented on any target, and the block may be left off.

There is no `unsafe`. Faber code is always checked. Code that must step
outside the checker is foreign code, written outside Faber.

---

## Critical Syntax Rules

1. **Type-first parameters**: `functio f(signatus x)` NOT `functio f(x: signatus)`
2. **Type-first declarations**: `fixum textus name` NOT `fixum name: textus`
3. **Iteration loops**: `itera ex/de collection fixum/varia item { }` or `itera ab range fixum/varia item { }` (verb-first, source, then binding)
4. **Parentheses around conditions are valid but not idiomatic**: prefer `si x ≻ 0 { }` or `si flag ≡ verum { }` over `si (x ≻ 0) { }`
5. **Scribe-family keywords claim statement-initial position only when not followed by `(`** — `nota x` is the output statement; a statement-initial `nota(x)` is a call to the identifier `nota`
