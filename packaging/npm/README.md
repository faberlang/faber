# npm (`faberlang`)

The npm install surface ships the prebuilt native `faber` binary with zero
`postinstall` scripts (`npm install -g faberlang` / `npx faberlang --version`):

- `@faberlang/darwin-arm64` — macOS Apple silicon binary (`bin/faber`)
- `@faberlang/linux-x64` — Linux x86-64 binary (`bin/faber`)
- `faberlang` — top-level wrapper exposing `faber`, `faberlang`, and `fsh` (`faber shell`) via `optionalDependencies` pinned to the exact release version

Packaging and publishing live in the public `faberlang/releases` repository
(`scripts/npm-package` + `.github/workflows/distribute-faber.yml`), triggered
natively on `release: [published]` with OIDC Trusted Publishing and Sigstore
build provenance (`environment: release-publish`, gated by repository variable
`ENABLE_NPM_DISTRIBUTE=true` on `faberlang/releases`).
