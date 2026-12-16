# Faber compiler

See [CONTRIBUTING.md](CONTRIBUTING.md) for local build and test instructions. External pull requests are currently closed.

Read [the language skill](skills/faber/SKILL.md) before working on Faber source and [the maintainer skill](skills/faberlang/SKILL.md) for compiler work. Use the live grammar and compiler to resolve discrepancies. Preserve diagnostics, locale parity and test coverage. Device, GPU, and cluster execution live in-tree (`radix-device-*`, `faber-device-runtime`); target source/kernel emitters live in `emitters/` or external `faber-emit-*` plugins.
