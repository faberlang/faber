# Library export roots: current behavior and root options

**Status:** characterization only. This note pins the library root and
export behavior that exists today and compares the options for changing it
later. It changes no manifest syntax, no default selection, no public
export, and no language semantics. The tests that pin every inventory below
live in `crates/radix-program/src/library_export_compat_test.rs`
(`library_export_compat_*`).

## Where things stand

A package manifest may declare an entry file under `[paths]`. Package
discovery uses that declared entry when present and otherwise falls back to
the source directory itself as the entry anchor
(`parse_manifest` in `crates/radix-program/src/discovery.rs`). Two selection
shapes therefore coexist:

- **Declared-entry libraries** have one entry file. Direct analysis through
  that file loads its import closure, and the entry module conventionally
  acts as the facade: its own `@ public` declarations plus the modules it
  re-exports with `public let` imports form its downstream surface.
- **Entryless libraries** declare no entry. Direct analysis of the package
  directory seeds every `.fab` file under the source root; there is no
  entry node, and every seeded file is a root.

Downstream packages do not import the entry as such. They address library
modules by provider specifier (`declib:facade`, `plainlib:beta`), and the
library interface loader parses the named module and its import closure.
The addressable surface of a provider is therefore the union of its module
specifiers, which is not the same set as the direct-analysis entry closure
of any one file. Which of those sets a future "root" default should name is
the open question this note records.

The export surface of one module is its public (and internal) declarations
plus, for each *public* import, the re-exported binding name and the
child's own surface flattened under it (`library_interface_export_surface`
in `crates/radix-program/src/library.rs`). Unmarked declarations and
`@ private` declarations are absent from that surface, and a private
(non-`public let`) import re-exports nothing.

## Before-change inventories (pinned by test)

These are the inventories as they exist before any root default changes.
"Direct analysis" means `analyze_package` on the library itself;
"downstream" means a separate consumer package analyzed against a library
home, importing by provider specifier.

### Fixture `declib`: declared entry, facade, private helper, outside module

Layout: manifest declares `entry = "facade.fab"`. `facade.fab` publicly
re-exports `producer` (`public let`), privately imports `helper`, and
defines `@ public fn facade_value()` in terms of `helper.bump(signed)`.
`producer.fab` defines `@ public fn produce()`. `helper.fab` defines
`@ public fn bump(signed)`, an unmarked `fn secret()`, and
`@ private fn hidden()`. `outside.fab` defines `@ public fn
outside_value()` and is imported by nothing.

| Observation | Result |
| --- | --- |
| Discovery | `spec.entry` is `src/facade.fab`; `spec.source_root` is `src` |
| Direct analysis via the entry file | entry node is the facade; nodes, closure roots, and local inputs are exactly `{facade.fab, producer.fab, helper.fab}`; `outside.fab` is not in the closure |
| `declib:facade` surface | `{facade_value, producer, producer.produce}`, all Public |
| `declib:helper` surface | `{bump}`, Public; `secret` (unmarked) and `hidden` (`@ private`) are absent |
| `declib:outside` surface | `{outside_value}`, Public |
| Downstream `declib:facade` consumer | succeeds (`facade.facade_value()`) |
| Downstream `declib:outside` consumer | succeeds, although `outside` is outside the entry closure |
| Downstream selective import of `secret` from `declib:helper` | fails with E0578 (selective import of a member missing from the export surface) |

Two exclusions are pinned separately because they have different causes:
`helper.bump` is absent from the *facade* surface because the facade's
helper import is private (no re-export), even though `bump` is public in
its own module; `secret` and `hidden` are absent from the *helper* surface
because unmarked and `@ private` declarations are never exported.

### Fixture `plainlib`: entryless, three independent roots

Layout: manifest declares no entry. `alpha.fab`, `beta.fab`, and `gamma.fab`
each define one `@ public` function (`alpha_value`, `beta_value`,
`gamma_value`) and import nothing.

| Observation | Result |
| --- | --- |
| Discovery | `spec.entry` equals the source-root directory (`src`); there is no entry file |
| Direct analysis | `entry` is `None`; nodes, roots, and closure roots are exactly `{alpha.fab, beta.fab, gamma.fab}` |
| `plainlib:alpha` / `:beta` / `:gamma` surfaces | `{alpha_value}` / `{beta_value}` / `{gamma_value}`, each Public |
| Downstream consumer of `plainlib:beta` and `plainlib:gamma` | succeeds |

The union of the three module surfaces — `{alpha_value, beta_value,
gamma_value}` — is this library's current public inventory. The test
computes the loss under a single-root assumption explicitly: keeping only
`alpha` as the root loses `{beta_value, gamma_value}`, and symmetrically
any single root loses the other two names. Downstream consumers already
depend on the non-alpha roots today, so the loss would be silent breakage,
not dead surface.

### Fixture `plainlib` plus an invalid archive sibling

Adding `archive.fab` containing `fn broken( {` to the entryless fixture:

| Observation | Result |
| --- | --- |
| Direct entryless analysis | fails; diagnostics include E0421 (expected type name) and E0112 (block end) from the invalid sibling, because whole-directory seeding parses every `.fab` file |
| `plainlib:beta` surface | still `{beta_value}`, Public |
| Downstream consumer of `plainlib:beta` | still succeeds, because per-module interface loading parses only `beta` and its import closure |

This asymmetry is current behavior worth recording on its own: an invalid
file that no module imports blocks direct whole-package analysis of an
entryless library while leaving downstream consumers of unrelated modules
unaffected. (For contrast, an explicit-file analysis of a declared entry
does not load an unimported sibling at all — see the source-closure
coverage in `crates/radix-program/src/source_closure_test.rs`.)

## Options for a future root default

Three options are on the table. None is adopted here; the comparison is
the deliverable, together with the inventories above that any adoption must
be checked against.

### Option 1: declared-entry-only

Require every library manifest to declare an entry file; remove the
entryless source-directory fallback. The entry module (a facade) is the
library's root surface.

- Compatibility: entryless libraries lose their implicit multi-root
  inventory. Under this option `plainlib` as written would keep at most one
  root's exports (`{alpha_value}` if `alpha` became the entry) and lose
  `{beta_value, gamma_value}` for downstream consumers. Modules outside
  the entry closure (today's `declib:outside`, still addressable by
  specifier) would need an explicit decision: re-exported through the
  facade, or no longer part of the published surface.
- Migration: each entryless library gains a facade entry that re-exports
  every former root with `public let` imports, preserving the flattened
  names (`facade.beta.beta_value`-style surfaces would need care: current
  consumers address `plainlib:beta` directly, and specifier addressability
  is separate from facade re-export). Invalid unimported siblings stop
  being seeded only when analysis goes through the entry file; directory
  seeding behavior would still need a ruling.
- Cost: smallest conceptual surface (one facade to audit), at the price of
  breaking the entryless shape outright.

### Option 2: entryless-all-roots (the current entryless default, kept)

Keep the fallback: no entry means the source directory seeds every module
as a root, and downstream addressability stays per-specifier.

- Compatibility: zero breakage. Both fixture inventories above survive
  unchanged, including downstream `plainlib:beta`/`gamma` and
  `declib:outside`.
- Migration: none. The cost is the implicitness this note exists to
  document: every `.fab` file added under the source root silently becomes
  a root, the public inventory has no single listing, and an invalid
  unimported sibling (the archive fixture) blocks direct analysis while
  downstream consumers keep working — an asymmetry users cannot predict
  from the manifest alone.

### Option 3: explicit root list

Add manifest syntax that enumerates a library's roots (for example a list
of entry files), with the declared-entry and entryless fallbacks retained
during a transition. The list names the modules whose union is the
published inventory.

- Compatibility: opt-in adoption preserves both fixture shapes — `declib`
  lists its facade, `plainlib` lists `alpha`, `beta`, and `gamma` — and no
  downstream specifier changes. If a later ruling removed the entryless
  fallback, an unlisted module would lose root status; whether it would
  also lose downstream specifier addressability (today's `declib:outside`
  situation) is a sub-decision the ruling must state explicitly.
- Migration: authors enumerate the roots their library already relies on
  (auditable against the unions pinned here); the archive fixture shows
  the benefit case, where an invalid or retired file can be left unlisted
  instead of forcing direct analysis to parse it. Tooling must define how
  the list interacts with directory seeding and with public re-exports
  before the fallback can be retired.
- Cost: new manifest syntax and new questions (seeding vs. addressability,
  defaults for a missing list) that need their own ruling.

## Decision required

Changing the default selection — adopting declared-entry-only, keeping
entryless-all-roots as the permanent rule, or adding an explicit root list
— alters which modules are roots, what direct analysis seeds, and
potentially which exports downstream packages can reach. That is a
manifest-syntax and language-semantics decision. **An explicit operator
decision is required before any default change is made**; this note records
that requirement and the evidence for it, and the accompanying tests pin
the current behavior so the eventual change can be measured. Recording the
need for that decision is not itself a ruling and changes nothing.
