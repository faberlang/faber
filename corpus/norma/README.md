# Norma corpus suite

The packages under `corpus/norma/<leaf>/<pkg>/` are Norma's proof cases, and
this directory is the suite that runs them (`corpus.toml`, `cases_dir = "."`).
Each package directory is one case; its id is its path here
(`clock/clock-routes`). Targets are chosen per invocation; the recipe tables in
`corpus.toml` override the harness defaults for this suite.
The Rust target uses the standard product recipe, which builds each package
through `faber build -t rust`.

Cases are embedded-only. They build against the Norma library and the runtime
carried by the `faber` binary itself, so `FABER_LIBRARY_HOME` and
`FABER_SUPPORT_PATH_OVERRIDE` must be unset; the runner refuses the suite when
either is set. Build the product binary first with the needed target features
(for example `cargo build -p faber --features full-targets,interpreter` to run
all four lanes below; `clif-jit` works with the default `cargo build -p faber`).

```bash
target/debug/faber corpus corpus/norma --target interpreter
target/debug/faber corpus corpus/norma --target rust
target/debug/faber corpus corpus/norma --target interpreter --filter fs/
target/debug/faber corpus corpus/norma --target go --filter clock/
```

No run results are committed: there are no per-case pins or known-result
rows. A case that fails on a target is reported separately.

Two Norma package sets are kept out of this suite for now:
`corpus/norma-integration/` (whole-stack integration packages, checked by
the opt-in sweep `scripta/corpus-sweeps norma-integration`) and
`corpus/norma-locale-la/` (a Latin-locale consumer probe).

## Adding a package

Create `corpus/norma/<leaf>/<pkg>/` with:

- `faber.toml` — the package manifest; it is what makes the directory a case.
- `src/main.fab` — the entry program, with a `+++ text stdout` section: the
  required stdout golden.

Optional, all in `src/main.fab`:

- a `+++ text stdin` section — the stdin fixture.
- a `+++ text stderr` section — the stderr golden.
- a `[case.expect]` table in the `+++ toml` header — an exit oracle (`exit`,
  `exit_nonzero`, `stdout_contains`, `stderr_contains`).

## Route coverage

Every public Norma function, and every method of a public class, must be reached
by a case or carry a recorded reason. The check is the suite's inventory gate
(`scripta/check-norma-suite`, part of the static gates, run by
`scripta/check-corpus-suite`); it fails on a case whose entry has no stdout
golden, on an uncovered route with no record, on a record whose route a case
already covers, and on a record that names no public route.

```bash
scripta/check-norma-suite --routes   # route<TAB>covering cases, "-" if none
```

A route is covered when a case's own source calls it, or calls a Norma function
whose body calls it (a facade reaches the wrapper it delegates to). A wrapper is
not covered by a case that only opens the raw `call 'leaf:route'` frame it
wraps. Method calls resolve by name within the modules a file imports. Records
live in `route-coverage.toml` under `[not-applicable]`, one reason per route;
delete a record when a case lands for its route.

## Runner bounds

| Case | Measured on this checkout | Bound |
| --- | --- | --- |
| `http/http-loopback` | 2.7 s | default 120 s |
| `websocket/websocket-loopback` | 2.3 s | default 120 s |

Both proofs split the exchange (`client.open_pending` / `client.finish_pending`,
`websocket.connect_open` / `connect_finish`), so one thread serves the listener and
the client and neither case needs a stored promise or a second process. The earlier
~62 s stall that ended in `IoFault.Io` (http-loopback) and the hang past 120 s
(websocket-loopback) came from draining a stored promise inline; with the split
neither reproduces. A runner run of either case past the default bound is a
finding: file it, never raise `timeout_secs`.
