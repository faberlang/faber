# Faber compiler

See [CONTRIBUTING.md](CONTRIBUTING.md) for local build and test instructions. External pull requests are currently closed.

Read [the language skill](skills/faber/SKILL.md) before working on Faber source and [the maintainer skill](skills/faberlang/SKILL.md) for compiler work. Use the live grammar and compiler to resolve discrepancies. Preserve diagnostics, locale parity and test coverage. Device, GPU, and cluster execution live in-tree (`radix-device-*`, `faber-device-runtime`); target source/kernel emitters live in `emitters/` or external `faber-emit-*` plugins.

## Write idiomatic Faber

Before writing or reviewing **any Faber code**, including scripts, examples and tests, read [Faber idioms](skills/faber/references/idioms.md) alongside the language skill. Resolve the file's locale first. Use the [pattern library](skills/faber/references/patterns.md) to review your changes before handing them off.

- **Use built-ins first.** Check the language and Norma before writing a helper. Use a set for membership, `.find()` for the first match, `.any()` or `.all()` for predicates, and `.map()` for one result per input. Use native ranges, mathematical operators, conversions and formatting where they express the intended behavior.
- **Keep explicit loops when they preserve behavior or reduce work.** A single loop can preserve tie-breaking, track related state or avoid extra passes and allocations. Check those tradeoffs before chaining collection operations. Measure performance claims on representative inputs.
- **Review the diff for hand-rolled equivalents.** Replace unnecessary reimplementations in changed code. For refactors, verify ordering, boundary cases, diagnostics and error behavior with focused tests. Compare exact bytes when changing encoders or wire formats.

## Scripts & Faber-Native Tests

- **Prefer Faber over Python and ad-hoc JavaScript/Node:** Python and ad-hoc JavaScript/Node scripts are deprecated for new scripts, tooling, and test harnesses whenever Faber can do the job (write JS only where target runtime code genuinely must execute in a browser/JS host).
- **Use `fsh` for supporting scripts:** Prefer writing scripts in Faber and running them with `fsh` (`faber shell`), which executes `.fab` or extensionless scripts directly on the Cranelift JIT with Python-style CLI arguments (`fsh script.fab --flag value`, `fsh -c '<statements>'`, `fsh -e '<program>'`, passing trailing args verbatim to `process.argv()`) and supports a line-1 `#!/usr/bin/env fsh` shebang right before `+++ toml`.
- **Co-locate tests with `+++ faber test`:** For Faber-native implementations (`emitters/`, stdlib, `native/` compiler crates, tools), write tests in Faber itself inside the file being tested using the dedicated `+++ faber test` section (runnable via `faber test`) rather than separate Python or JavaScript test scripts.
