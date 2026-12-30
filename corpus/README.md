# The corpus tree

One `corpus/` whose subtrees say what each thing is. Case material lives here,
and so do the suites that run it: `reference/`, `product/`, `behavior/`,
`device/`, and `norma/` each carry their own `corpus.toml` beside their cases.
Run one as `faber corpus corpus/<suite> --target <t>`.

For an experimental unified ISA run on macOS arm64, set
`FABER_CORPUS_RESIDENT_ISA=1` with `--unified --targets isa`. Each private
worker keeps at most one 8 MiB prepared image and runs each invocation in a
fresh isolated child. Objects or execution contexts the loader cannot support
use ordinary linking instead. The option applies only to trusted, locally
emitted ISA objects.

Real-world workloads, simulations, inference/training throughput ladders,
stencils, and CPU/GPU benchmarks live in the public [`faberlang/proof`](https://github.com/faberlang/proof)
repository.

| Subtree | What it is |
| --- | --- |
| `reference/` | the language exempla, one file per term at `reference/<kind>/<term-slug>/<file>.fab`, plus the `faber explain` registry and the generated `measurement/` JSON |
| `behavior/` | behavior cases extracted from Rust unit tests — one case directory per case, no manifests, no pins, oracles in the files |
| `product/` | package-shaped product fixtures, one `faber.toml` package per case |
| `format/` | `faber format` fixtures: `.fab` inputs with their `.format.expected` output; not a suite |
| `norma/` | the Norma suite: proof packages, one package per case at `norma/<leaf>/<pkg>/{faber.toml,src/main.fab}`, plus `route-coverage.toml` |
| `norma-integration/` | whole-stack Norma integration packages, checked by `faber check` in the opt-in sweep `scripta/corpus-sweeps norma-integration`; not yet a suite |
| `norma-locale-la/` | a Latin-locale Norma consumer probe; not yet a suite |
| `device/` | compiler and device micro-fixtures (`c4-*`, `a1-*`, `a2-flood-stencil`, `runtime-transpose`, etc.) loaded by `crates/faber` tests (`corpus/device/corpus.toml`) |

Run outcomes are compared, not committed. `scripta/corpus-legs` writes one
`<target>.jsonl` leg log per target to a run directory; keep one run as the
baseline and diff a candidate run against it:

```bash
scripta/corpus-legs --out /tmp/corpus-baseline
scripta/corpus-legs --out /tmp/corpus-candidate
python3 scripta/corpus-legs-compare.py /tmp/corpus-baseline /tmp/corpus-candidate runner rust
```

The comparison names each target's newly failing, newly passing,
pass/refused and added/removed cases with their reason, exits `1` on a
regression, and exits `2` on a usage error or missing log.
`scripta/corpus-legs-summary.py --baseline /tmp/corpus-baseline /tmp/corpus-candidate`
delegates to it. No per-case per-target outcomes file lives in git. Declared
target capability refusals stay in the repo (the suite case manifests and
`radix-target`), and the corpus suite gates check them.

Per-subtree detail: `reference/README.md`, `behavior/README.md`, `norma/README.md`,
`product/README.md`.

The standards that cut across the subtrees:

- **Oracles live in the files.** Expectations are `+++ text|json|jsonl|base64
  stdin|stdout|stderr` sections (and the `diagnostics` header key for reject
  oracles); a missing section is not checked. A `+++ faber test` section is
  an oracle too: on the runner target `faber corpus` runs it with
  `faber test --device interpreter --forbid-only` and fails the case on any failed test. No
  `.expected` sidecars, no committed run outcomes.
- **The case directory is the unit**, named for what it tests; a `faber.toml`
  manifest only when the case is manifest-shaped. Grouping directories are by
  subject; provenance survives as `origin =` data.
- **A case id is a path.** A case's id is its path in its suite, relative to
  its `cases_dir`. Moving or renaming a case renames its row; its oracle travels
  with it.
