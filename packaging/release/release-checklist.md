# Faber release checklist

The release PR (see `release-runbook.md`, Releasing):

- [ ] Bumps `crates/faber/Cargo.toml` to `X.Y.Z`, with `Cargo.lock` and
      `release-manifest.yaml` agreeing (`faber-regen-lock --check`,
      `validate-release-manifest`). Both source pins name the current main
      base, and only release metadata differs from it; the launcher digest is
      pinned from the built launcher bytes before publication, never a
      placeholder, and the build's identity receipts stay with the release.
- [ ] Adds `packaging/release/notes/vX.Y.Z.md`, drafted with the
      `release-notes` skill and marked final
      (`> **Status**: final — faber/vX.Y.Z, <date>`).
- [ ] Lists any known reds from the PR checks in the notes, classified
      `residual` or `block_range`; a `block_release` finding holds the PR.

After it merges, the `Release Faber` run on `main` must end with every job
green: plan, build (each target), publish, export, tap, site. A failed job is
re-run, never worked around by hand. Existing public releases and tags are
never moved, deleted or overwritten.
