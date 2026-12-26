# Faber release runbook

**Status**: current after the release-on-version-bump ruling (2026-11-11)

The private Radix repository builds the `faber` product binary against the
Radix compiler/library workspace. A private source tag is `faber/vX.Y.Z`; the
immutable public release identity is
`faber-vX.Y.Z` in `faberlang/releases`.

## Inputs

`release-manifest.yaml` must pin its source rows, `faber` and `radix`; both are
this repository. The runtimes (`runtime/rust`, `runtime/go`,
`runtime/typescript`, `runtime/swift`) and the grammar live
in-tree, so no sibling checkout is needed. No build or release input may use
the retired `faber-runtime` repository.

## Local proof

Optional: the release workflow runs the same build and packaging steps. Use
this to reproduce a failure locally, from the private Radix root:

```bash
python3 scripta/validate-release-manifest release-manifest.yaml \
  --expected-version X.Y.Z --source-identity HEAD
python3 scripta/faber-regen-lock --check
./scripta/generate-native
cargo build --locked --release -p faber-bundle --bin faber-thin --no-default-features --features emit-rust
./scripta/generate-fab-emitters --faber target/release/faber-thin
cargo build --locked --release -p faber-bundle --bin faber-full --features prebuilt-clif-runtime
target/release/faber-full --version
```

Assemble and smoke one target archive:

```bash
scratch="$(mktemp -d)"
python3 scripta/assemble-dev-kit \
  --version X.Y.Z \
  --triple TARGET \
  --binary target/release/faber-full \
  --out dist \
  --manifest "$scratch"
# clean-room payload verify: all eight embedded reader locales render a
# diagnostic, embedded-reference lookup + launcher manifest digest pin, D1
# runtime-source manifest form; negatives — launcher tamper, unknown reader
# locale.
python3 scripta/verify-dev-kit \
  --payload "dist/dev-kit-X.Y.Z-TARGET" \
  --version X.Y.Z \
  --manifest "$scratch/release-manifest.yaml"
python3 scripta/package-archive \
  --staging "dist/dev-kit-X.Y.Z-TARGET" \
  --component faber \
  --version X.Y.Z \
  --triple TARGET \
  --out dist
python3 scripta/smoke-test-release-archive \
  --archive "dist/faber-vX.Y.Z-TARGET.tar.gz" \
  --version X.Y.Z \
  --triple TARGET
```

The deep check, for when the PR's own checks are not enough evidence (it is
not a step of the release):

```bash
./scripta/release-gate --no-fail-fast --locked-release-build
```

Run it once on the exact candidate after the cheap gates pass. Two traps make it
report success without proving anything, and both happened on the 1.19.0 cut:

- Everything after `--` is passed to `cargo test` as a test-name filter. A run
  with `-- locked-release-build` skipped the locked build and the leakage scan
  and ran zero in-tree tests, and still exited 0.
- Do not set `CARGO_TARGET_DIR`. The leakage scan reads
  `target/<triple>/release/faber-full` inside the tree, and finds nothing to scan
  when the build went elsewhere.

Read the result, not only the exit code: the export half and the in-tree
`cargo test --workspace` each report their passed and failed counts, and both
must be non-zero runs. Classify every failure as described below.

### Corpus release legs

`scripta/corpus-release` is the release corpus verifier. It runs one
`target/debug/faber-full corpus corpus/<suite> --target <t>` leg per release suite
(`corpus/reference`, `corpus/product`, `corpus/simulations`) and target, and
exits 0 only when every leg reports `failed: 0`. There are fourteen target
legs: `runner`, `rust`, `canonical`, `go`, `ts`, `wasm`, `llvm`, `clif`,
`sexp`, `swift`, `roundtrip`, `mir`, `python`, `gpu`. (`swift` is optional and
runs only when `swiftc` is on `PATH`; it is announced as skipped otherwise.)

The `gpu` leg runs only on a Metal host. On every other host it is not
launched and the run prints `gpu skipped: no GPU` — a loud skip, never a silent
pass.

Measured leg times (build host):

| Leg | Measured | Date |
| --- | --- | --- |
| `gpu` | 3s | 2026-10-19 |
| `wasm` | 9s | 2026-10-18 |
| `mir` | 11s | 2026-10-18 |
| `llvm` | 29s | 2026-10-18 |
| `go` | 30s | 2026-10-18 |
| `swift` | 31s | 2026-10-18 |
| `python` | 32s | 2026-10-19 |
| `roundtrip` | 33s | 2026-10-18 |
| `ts` | 86s | 2026-10-18 |
| `runner` | 90s | 2026-10-18 |
| `canonical` | 105s | 2026-10-18 |
| `clif` | 111s | 2026-10-19 |
| `sexp` | 136s | 2026-10-18 |
| `rust` | 149s | 2026-10-18 |

The eleven rows dated 2026-10-18 were published with the release; the `gpu`,
`python` and `clif` rows are the measurements recorded beside their legs in
`scripta/corpus-release` (`# measured gpu/python/clif`).

## Release gate classification

The release gate is run like an Auditor gate, not as "everything green". Every
finding from the gate is classified, and only one class holds a release:

| Class | Meaning | Release action |
| --- | --- | --- |
| `residual` | A defect that blocks nothing material: one test, an esoteric feature in one target's code generation, a minor target. | Ships. Listed as a known issue in the notes; a follow-up is filed. |
| `block_range` | Blocks a defined set of functionality: a feature, or a feature on specific targets. | Ships, with that range documented in the notes as unsupported or known broken — unless the range is the release's headline feature, which makes it `block_release`. |
| `block_release` | Blocks the whole release: a regression or silent wrong output in core functionality on a major target (runner, rust, go, ts, swift, llvm), a crash in a common path, broken install, packaging or publish, or a security issue. | Holds the tag until fixed. |

Operator ruling (2026-10-23): a release of the language is not held because
one test or one esoteric feature of one target's code generation is not
working. Only `block_release` findings hold the tag. The release notes say how
the release was gated and group the known issues by class.

## Releasing

Operator ruling (2026-11-11): a release is a small PR into `main` that changes
the faber version. Nothing else is done by hand.

1. Ordinary PRs into `main` carry the work. The PR is the release gate: it is
   reviewed green, and any known reds it lists go into the release notes,
   classified as above.
2. The release PR bumps `crates/faber/Cargo.toml` (and `Cargo.lock`, and
   `release-manifest.yaml` where it pins the version) and adds
   `packaging/release/notes/vX.Y.Z.md`, marked final. The version bump and the
   manifest land in the release PR, so its first-parent diff on `main` carries
   the manifest the release-intent gate requires.
3. `.github/workflows/needs-release.yml` prepares and builds a release branch
   before publishing and merging its PR. The manual `release-faber.yml` workflow
   validates an unpublished version before running:

| Job | What it does | Already done when |
| --- | --- | --- |
| `plan` | reads the version; validates the manifest and notes | the version is already public |
| `build` | `locked-release-build`, `scan-release-leakage`, dev kit assemble/verify, package, smoke, per target | — |
| `publish` | uploads a draft to `faberlang/releases`, downloads it back, checks the sums, makes it public; tags the commit `faber/vX.Y.Z` | the release is public and the tag points at the commit |
| `tap` | `scripta/homebrew-formula` into `faberlang/homebrew-tap` | the formula names X.Y.Z |

The manual workflow is dispatched explicitly; it is not triggered by a push.

**When a job fails.** Before `publish` succeeds nothing is public: fix the
cause and retry the same commit (a leftover draft is replaced). A fix that
changes the release tree requires a fresh cut and fresh pins against its base;
a bare fix push stops at `plan`. The release PR must be based on current main:
a diverged merge fails the identity gate. The branch-first route validates its
prepared base before building. Its publish job re-validates the built
release commit's identity (declared version and source pins against its
first-parent manifest base) before re-pinning, and the publication gate
re-checks the version before anything goes public. A tracking issue may
omit the launcher digest: preparation then writes the zero placeholder as a
declared provisional pin, and the publish job re-pins the manifest from the
built launcher bytes and pushes that commit on the release branch before
anything is public. The tag points at the pinned commit. Before publication the downloaded archives
must contain at least one launcher whose digest is the pinned one; a
placeholder is refused. The manifest does not name its target.
After `publish` succeeds, use "Re-run failed jobs", or run the workflow by hand
from `main`; finished work is skipped. The branch-first
workflow handles its own finalization; export follows separately.

**The export is append-only.** `export.py` re-derives the public history from
today's `paths.txt` and rewrite rules, so any rule change alters old commits.
`append.py` keeps the push a fast-forward: radix commits already in the last
public release map to their public twins, and only new commits are replayed
onto public `main` with their exported trees. This is what the 1.19 release
did by hand.

**Setup.** `FABER_PUBLISH_TOKEN` is a fine-grained token of a radix admin (the
`tags: admins only` ruleset blocks other actors from creating `faber/v*`) with
contents read/write on `faberlang/faber`, `faberlang/releases`,
`faberlang/faber`, `faberlang/homebrew-tap` and `faberlang/faberlang.dev`.
Automated commits use the operator identity.

**Install surfaces.** `install.sh` installs the latest release unless given
`--version`, so it never goes stale. aqua (and mise through it) read
`faberlang/releases` directly.

## Matrix refresh

The public compatibility matrices (`faber/docs/EBNF_MATRIX.md`,
`faber/docs/CONVERSIO_MATRIX.md`) are rendered from the measurement JSON that
Radix regenerates at the end of its test ladder and commits at radix release
(`radix/corpus/measurement/*.json`, via `radix/scripta/emit-compat-json.py`).

After the Radix release carrying fresh measurement lands, refresh the public
matrices in the faber repo (faber checkout beside radix):

```bash
cd faber
python3 scripta/render-matrices.py          # render in place
python3 scripta/render-matrices.py --check  # fails if committed docs are stale
```

Commit the rendered matrices in the faber repo as part of the faber release
commit. The renderer never runs the exempla build — it is pure presentation
over the JSON data contract.
