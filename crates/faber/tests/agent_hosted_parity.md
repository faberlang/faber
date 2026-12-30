# Hosted agent parity receipt

The exact case `agent_hosted_parity_test::ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler` passed in **1.79 s** against the proposed hosted startup, including its bounded shutdown fix and explicit shutdown-error assertions. It ran an actual `faber-bare` for ordinary and `--hosted` CLI modes and the public `prepare_hosted` API for embedding. The temporary CLI package used real CLI and host sources with agent code emitted by the installed Faber 1.44 release. This is pre-merge startup evidence, not a matching-source Stage-1 build. A rerun against merged startup is pending.

The scoped invocation used a temporary package manifest and one exact test:

```sh
FABER_VERIFY_ONLY=1 CARGO_INCREMENTAL=0 cargo test --offline --features agent \
  --manifest-path <temporary-cli-manifest> --test hosted_parity_proof \
  agent_hosted_parity_test::ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler \
  -- --exact --nocapture
```

A local scripted HTTP provider and owned workspace supplied deterministic inputs. All three modes matched initial provider messages, assistant tool-call IDs and order, compiler and workspace outputs, final text, and usage. A read-only write was denied; final synthesis omitted tools. Hosted and embedded catalogs matched; the ordinary catalog intentionally lacked `history_lookup`. A second script edited the workspace, then held two filtered read-only child requests at a barrier before answering either; all three modes produced the expected reads, denied writes and unique completion notes. Hosted interruption of a pending HTTP request and a running registered shell tool completed with no unconfirmed operations. Environment and workspace state were isolated; the fixture uses bounded watchdogs.

Separate component controls provide narrower evidence:

- [`one_owner_parks_parent_runs_registered_child_and_delivers_once`](../../faber-compiler-host/src/hosted/children_test.rs) exercises a parked parent and child with one blocking plugin slot using hosted test futures. [`generated_sessions_share_reactors`](../../faber-compiler-host/tests/reactor_sessions.rs) combines generated sessions with wake coalescing and fairness checks.
- [`reference_hosted_turns_preserve_raw_history_and_usage`](../../faber-compiler-host/tests/reactor_sessions.rs) exercises shared compaction in a generated loop and passed in 0.01 s with a scripted provider.
- [`generated_mesh_two_way_correlated_conversations`](../../faber-compiler-host/tests/mesh_conversations.rs) is the generated Mesh control. The separate process control `independent_processes_exchange_and_restart` passed in 0.44 s against merged authenticated Mesh with pinned identities and two processes on one machine; its pipe-bridge mode passed in 0.47 s, including worker crash and EOF cleanup ([issue #3827](https://github.com/faberlang/faber/issues/3827)).

These controls do not establish CLI/embedding parity for compaction or Mesh. Two-machine Mesh, exact interrupted transport-correlation replay, peer-message provenance, and a one-slot starvation matrix across all three entry points remain unverified. This is not evidence that #3733 is resolved.
