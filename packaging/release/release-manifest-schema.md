# Faber release manifest schema

**Status:** accepted — validation step 1 decision record (component-release-streamline)
**Date-stamped:** 2026-08-07
**Resolves:** campaign Open Question 2 (product input manifest: schema,
location, update authority, pinned inputs, exclusions)
**Companion:** [`release-contract.md`](release-contract.md) (release contract,
channels, identity, authority context), `process-versioning-and-deps.md`
(canonical fact set), `../factory/faber-onboarding/package-and-lock-contract.md`
(sibling: package **semantics** — the distinction below is recorded, not
merged).

> This document defines the schema and its governing decisions. The committed
> manifest is validated during release preparation; current build recipes use
> a scratch manifest rather than consuming the committed artifact (§8).

---

## 1. Purpose

A committed, machine-readable **input/pin manifest** that a release intent
locks to. It exists because today there is **no build-consumed pin manifest**:
generated Rust resolves the runtime through a path dependency (the runtime is
in-tree at `runtime/rust`; a released binary embeds its sources), and the
faber release CI historically checked out siblings at moving default-branch
tips (`process-versioning-and-deps.md` §3.5, §4 B7;
`stage0-baseline.md` §3). Two builds of the same Faber tag at different times
can produce different binaries. Source-base validation reduces identity drift;
the committed artifact is not yet an input to the shipping build.

The manifest is the enforcement mechanism behind the release object model
(CAMPAIGN "Release Object Model"): exact source identity → candidate manifest
→ verified artifacts → publication → promotion → receipt.

## 2. Schema name and location

**Decision (accepted):**

| Item | Decision |
| --- | --- |
| Schema | **`release-manifest.schema.json`** (JSON Schema draft 2020-12), human-readable companion example `release-manifest.example.yaml` |
| Instance file | **`faber/release-manifest.yaml`** at the faber repo root, committed alongside the D1 support-source table (`radix/crates/faber/src/package/runtime_sources.rs`) |
| Consumers | Release preparation and CI validate the committed file; shipping builds use a scratch manifest (§8) |
| Validation | The instance validates against the schema at prepare time (validation step 3) and in CI; a manifest that fails validation is a hard stop |

Schema documents live under `packaging/release/`; the **instance** lives in
the repo root because it is build input, not documentation.

## 3. Top-level structure

```yaml
schemaVersion: "1"            # schema revision; instance format
manifestName: faber-release
releaseIntent:
  component: faber             # faber | radix | cista
  version: "1.5.0"
  channel: stable              # development|candidate|stable|lts|hotfix (release-contract.md §4)
  line: "1.x"                  # explicit major line per policy.md
pinnedInputs:
  source: [ ... ]              # §4 — exact source commits
  packs: [ ... ]               # §6 — dev-kit payload section (release-owned packs)
versionSources: [ ... ]        # §5 — authoritative version sources
exclusions: [ ... ]            # §5 — intentional exclusions
publication:                   # §7 — identity, host, latest rule
  releaseTag: faber-v1.5.0
  host: faberlang/releases
  advancesGlobalLatest: true
```

Every release-changing field is derived from the decisions in
`release-contract.md`; the manifest records, it does not re-decide.

## 4. Pinned inputs — source repos

**Decision (accepted):** the manifest pins **source repos at exact immutable
commits** (tagged commit SHA, or the explicit commit where no tag exists):

| Input | Identity to pin | Why |
| --- | --- | --- |
| `faber` | pre-bump release base SHA | source base for the release edits |
| `radix` | the same base SHA | the compiler and product share one repository |

The gate checks these pins against the release base (§5); it does not check
out the pins for the build. The release commit includes the allowed bump and
notes edits on top of that base.

## 5. Authoritative version sources and intentional exclusions

**Decision (accepted):**

- **Authoritative version sources** are the private Faber and Radix component
  manifests, exactly as the version-validation gates enforce. The tag must
  equal the manifest version.
- **Intentional exclusions:** private-workspace `crates/hygiene-ratchet` stays
  at `0.1.0` and is **not** release-aligned. Repos without a release-owned
  build input have no version or exclusion row. Library
  distribution is component-owned (norma with norma, cista with cista), never
  a faber-manifest pack payload (§6).
- A mismatch between the manifest version, public release tag, and component
  manifest is a hard stop at prepare time and in CI. The private release tag is
  created after publication and is not resolved by this pre-publication gate.
- **CI identity gate.** `release-faber.yml` runs the validator with
  `--expected-version` and `--source-identity` against the checked-out release
  commit. Both source pins must resolve to the first parent of the latest
  first-parent manifest commit. A merge commit must have been based on that
  parent; a squash commit has the same first-parent base. Relative to that
  base only `release-manifest.yaml`, `Cargo.lock`, `crates/faber/Cargo.toml`,
  the public README and installer, and the current version's release notes may
  change. This identifies the pre-bump source base plus those release edits;
  it does not claim the pins equal the final release commit. A retry with an
  identical tree passes; other changes require a fresh cut and pins.
- The branch-first `needs-release.yml` validates `--prepared-base` before
  pushing and building: its base is the current `main` SHA, and the same pin
  and file checks apply. A prepared manifest may carry the zero launcher
  placeholder as a declared provisional pin; the release lane re-pins the
  digest from the built launcher bytes before anything is public, and
  publication refuses the placeholder. Before that re-pin the publish job
  re-validates the built release commit with `--expected-version` and
  `--source-identity`, and the publication gate checks `--expected-version`
  alongside the archive digests, so a manifest whose declared version, tag,
  component manifests or pins disagree with the built tree cannot go public.
  Before publication both workflows compare the launcher digest with the
  `bin/faber` payload in at least one of the two downloaded native archives.
  This confirms a built payload matches, not which target the manifest names.

## 6. The dev-kit payload section (faber-onboarding Stage-2 target)

Per the council-4 routing-authority decision (`release-contract.md` §1), the
faber-onboarding dev-kit payload manifest is authored as **a section of this
single schema** — the `pinnedInputs.packs` list — never as a parallel
document.

Each release-owned pack row carries the payload facts the onboarding campaign
defined: **component, version, digest, compatibility bound, license,
destination**.

```yaml
pinnedInputs:
  packs:
    - name: launcher            # e.g. the faber binary archive
      component: faber
      version: "1.5.0"
      digest: sha256:...        # of the released artifact
      compatibility: "... major-lane / ABI bound ..."
      license: MIT
      destination: ...          # install/prefix path decided by onboarding
```

**Component-owned distribution (operator ruling, 2026-08-15):** the faber dev
kit carries **no library pack**. Library content distributes with its owning
component — norma with norma, cista with cista — so the manifest pins no
library-pack digest or destination (cista precedent: cista ships cista).
Reader-locale packs and the `faber explain` reference are embedded in the
launcher binary (`embedded-locale-packs`); they are not a kit payload. The
packs above are the complete set: launcher.

The **shape** (pack taxonomy, discovery, core-vs-optional rules) is defined by
the sibling campaign's `dev-kit-contract.md` (validation step 1, content only);
validation step 2 of that campaign **encodes** the payload into this section under this
process contract's review. This schema owns the release-pin meaning of the
rows; it does not re-define dev-kit content semantics.

**Distinction recorded, not merged:** this document (release **pins**) is
distinct from the sibling `package-and-lock-contract.md` (package **semantics**
— Norma model, portable lock identity, restore command, dependency-graph
placement). The manifest records *what is released and pinned*; the package
contract defines *how packages resolve and lock*.

## 7. Update authority

**Decision (accepted):** the manifest is updated **only as part of the release
prepare step** under the authority model in `authority.md`:

- **Proposer** drafts the manifest change with the release intent (version,
  channel, pinned source SHAs, pack selection).
- **Verifier** checks every pin against live evidence (tag SHAs, version
  sources §5, pack digests) before the commit.
- **Tagger/signer** commits the manifest with the bump+lock single commit for
  the release (`faber/AGENTS.md:134-135`).
- **Ad-hoc edits outside a release intent are rejected** — the manifest is a
  freeze artifact, not a living config file.

## 8. Relationship to the schema consumers

- **Local preparation** validates the committed file. The dry-run recipe
  (`worktree-dry-run-recipe.md`) rehearses manifest generation and consumption
  with no public effect; `locked-release-build` uses a scratch manifest.
- **CI builds** (faber `release.yml`) validate the committed manifest's
  identity (§5) before building. The build itself resolves a freshly generated
  manifest (`locked-release-build` passes a scratch manifest to
  `assemble-dev-kit`); source pins are checked before building, and the
  downloaded archive launcher digest is checked before publication. validation step 8
  is intended to make CI consume the committed manifest.

## 9. References

- `release-contract.md` — contract, channels, identity, authority context.
- `process-versioning-and-deps.md` §3.5 / §4 B7 — the pin gap this closes.
- `stage0-baseline.md` §3, B11 OQ2 — evidence for the missing manifest.
- `../factory/faber-onboarding/{delivery-stage1.md, dev-kit-contract.md,
  package-and-lock-contract.md}` — payload-shape owners (read-only here).
