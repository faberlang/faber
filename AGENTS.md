# Faber compiler

See [CONTRIBUTING.md](CONTRIBUTING.md) for local build and test instructions. External pull requests are currently closed.

Read [the language skill](skills/faber/SKILL.md) before working on Faber source and [the maintainer skill](skills/faberlang/SKILL.md) for compiler work. Use the live grammar and compiler to resolve discrepancies. Preserve diagnostics, locale parity and test coverage. Device, GPU, and cluster execution live in-tree (`radix-device-*`, `faber-device-runtime`); target source/kernel emitters live in-tree under `emitters/` (pure Faber) and `emitters-rs/` (Rust).

## Write idiomatic Faber

Before writing or reviewing **any Faber code**, including scripts, examples and tests, read [Faber idioms](skills/faber/references/idioms.md) alongside the language skill. Resolve the file's locale first. Use the [pattern library](skills/faber/references/patterns.md) to review your changes before handing them off.

- **Use built-ins first.** Check the language and Norma before writing a helper. Use a set for membership, `.find()` for the first match, `.any()` or `.all()` for predicates, and `.map()` for one result per input. Use native ranges, mathematical operators, conversions and formatting where they express the intended behavior.
- **Keep explicit loops when they preserve behavior or reduce work.** A single loop can preserve tie-breaking, track related state or avoid extra passes and allocations. Check those tradeoffs before chaining collection operations. Measure performance claims on representative inputs.
- **Review the diff for hand-rolled equivalents.** Replace unnecessary reimplementations in changed code. For refactors, verify ordering, boundary cases, diagnostics and error behavior with focused tests. Compare exact bytes when changing encoders or wire formats.

## Fast verification for Faber changes

Use the installed `faber` for Faber-only changes, including emitters, Norma, scripts and tests. **Do not rebuild the compiler** to check or debug Faber source. Leave full compiler builds and corpus sweeps to post-merge verification and Danger Zone or Edge release jobs.

For target-specific audits, use the same executable for `--version`, `targets` and emission. Check the selected target's `plugin=` in `targets`: when a bundled emitter is available, confirm it is in-process (for example, the Rust target reports `plugin=in-process://faber-emit-rust`). Prefer a bundled or Stage 1 binary matching the revision under audit over a thin CLI that resolves an older disk plugin; the CLI version alone does not identify the emitter. Record the provider and revision with findings. If no matching artifact is available, distinguish released behavior from current main rather than treating it as evidence of main.

**Format every changed Faber file in common mode and enforce the complexity budget.** From the repository root, run these commands for each file (set `file` to its path).

```sh
faber format --common --write "$file"
faber check --library-home native --deny W0046 "$file"
```

Review the formatting diff. Use `faber format --common --check <file>` to verify formatting without writing. Plain `check` can succeed with a complexity warning. If W0046 comes from an unchanged dependency, compare with the base revision and report it separately. Keep the budget intact.

A passing check is sufficient for routine source validation. For behavior changes, run focused `faber test` cases. For compilation failures, read the diagnostic first, then use `faber check --lower` or a supported target check such as `faber check -t clif` on the smallest reproducer. If you need an executable, build just that file with `faber build -t clif` or the relevant target. Use `--library-home native` when resolving in-tree libraries.

## Inspect generated code for performance

For performance-sensitive changes, emit the affected file or a small representative caller before and after the change. First apply the provider check above to each target, using the same executable for version, targets and emission; record the provider and revision alongside the generated-code findings. Start with `faber emit -t rust <file>` for readable source, `faber emit -t lir <file>` to inspect lowering, or `faber emit -t isa <file>` for a supported native object. Disassemble binary output. Build or check only the relevant output when needed.

Look for simple arithmetic expanding into repeated overflow or bounds checks, unnecessary conversions, allocations, copies, temporary collections and runtime calls inside hot loops. Try an equivalent idiomatic Faber expression that makes range or size facts visible. For example, bind a repeated arithmetic expression to a named intermediate and check whether the compiler can reuse a proven bound. Preserve overflow, trap and error behavior.

Re-emit with the same target and options to confirm what changed. Verify boundary cases with focused tests. Measure representative inputs before claiming a speedup, since later optimization can remove work visible in generated source.

## Scripts & Faber-Native Tests

- **Prefer Faber over Python and ad-hoc JavaScript/Node:** Python and ad-hoc JavaScript/Node scripts are deprecated for new scripts, tooling, and test harnesses whenever Faber can do the job (write JS only where target runtime code genuinely must execute in a browser/JS host).
- **Use `fsh` for supporting scripts:** Prefer writing scripts in Faber and running them with `fsh` (`faber shell`), which executes `.fab` or extensionless scripts directly on the Cranelift JIT with Python-style CLI arguments (`fsh script.fab --flag value`, `fsh -c '<statements>'`, `fsh -e '<program>'`, passing trailing args verbatim to `process.argv()`) and supports a line-1 `#!/usr/bin/env fsh` shebang right before `+++ toml`.
- **Co-locate tests with `+++ faber test`:** For Faber-native implementations (`emitters/`, stdlib, `native/` compiler crates, tools), write tests in Faber itself inside the file being tested using the dedicated `+++ faber test` section (runnable via `faber test`) rather than separate Python or JavaScript test scripts.
