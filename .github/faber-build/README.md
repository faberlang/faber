# Edge emitter checks

The edge workflow prepares one snapshot for macOS and Linux. Stable targets are
Rust, Python, TypeScript (`ts`), Go, Metal and CUDA. Each must pass on both
platforms at the same revision. Preview failures open owner issues without
blocking a release. Experimental failures appear only in the report.

## Extracting an emitter

1. Use the repository name `faberlang/faber-emit-<target>` and give the Faber
   GitHub App read access to contents and write access to issues. Put
   `edge-probe.json` on the default branch. Use a small, standalone source
   program and a literal substring that the emitted output must contain.

   ```json
   {"tier":"preview","source":"main {\n    let int n ← 4217\n}\n","contains":"4217"}
   ```

2. Publish a stable `faber-emit-<target>-vX.Y.Z` tag in `faberlang/releases`
   with `<tag>-<triple>.tar.gz` for `aarch64-apple-darwin` and
   `x86_64-unknown-linux-gnu`. Each archive must contain
   `bin/faber-emit-<target>` and have a GitHub SHA-256 digest.
3. The first stable plugin release takes over the existing target. A repository
   with no release does not replace a built-in or workspace member. After
   publication any missing asset or failed probe stays red without fallback.
   The six required targets cannot be downgraded by an emitter contract.

For pure Faber plugins, add a member to `emitters/faber.toml`. Both
platforms use the same
tracked source tree as the compiler. When a standalone release shares a
target, the in-tree probe is also retained as `workspace-<target>`.
The member's `edge-probe.json` can also specify a relative `fixture` path
instead of inline source. The runner uses the member's manifest entry via
`faber run` and verifies that external emission was invoked. The test adapter
changes only the dispatch name to avoid built-in shadowing. It preserves
the plugin's real schema versions. No target compiler or hardware is required.

The pinned edge report records the owner, maturity, version or commit, and
result per target and platform. Lean retains the stable failure history.
Owner reports group failures per repository and tier and link the Radix run.


## Pull request check

Run `python3 scripta/check-public-emitters` to validate membership, entry
points and package boundaries. Pass `--faber <path>` with a LIR-enabled
compiler to lower every package and run every public probe through the
actual plugin handshake. This needs no external emitter release. Standalone
providers are still tested separately by the scheduled edge workflow.
