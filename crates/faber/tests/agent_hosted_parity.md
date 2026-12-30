# Hosted agent parity receipt

The exact case `agent_hosted_parity_test::ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler` passed in **1.60 s** against merged main at `dcf868d5b2006c3dbcc5c0fbaf8cbbd07cbf9ef0`, including the bounded shutdown fix and explicit shutdown-error assertions. It ran an actual `faber-bare` for ordinary and `--hosted` CLI modes and the public `prepare_hosted` API for embedding. The temporary CLI package used the repository's CLI and host sources with agent code emitted by the installed Faber 1.44 release.

The scoped invocation used a temporary package manifest and one exact test:

```sh
FABER_VERIFY_ONLY=1 CARGO_INCREMENTAL=0 cargo test --offline --features agent \
  --manifest-path <temporary-cli-manifest> --test hosted_parity_proof \
  agent_hosted_parity_test::ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler \
  -- --exact --nocapture
```

A local scripted HTTP provider and owned workspace supplied deterministic inputs. All three modes matched initial provider messages, assistant tool-call IDs and order, compiler and workspace outputs, final text, and usage. A read-only write was denied and final synthesis omitted tools. Hosted and embedded catalogs matched. The ordinary catalog intentionally omitted `history_lookup`. A second script edited the workspace, then held two filtered read-only child requests at a barrier before answering either. All three modes produced the expected reads, denied writes and unique completion notes. Hosted interruption of a pending HTTP request and a running registered shell tool completed with zero unconfirmed operations. The fixture isolates environment and workspace state and uses bounded watchdogs.

Separate component controls provide narrower evidence:

- [`one_owner_parks_parent_runs_registered_child_and_delivers_once`](../../faber-compiler-host/src/hosted/children_test.rs) exercises a parked parent and child with one blocking plugin slot using hosted test futures. [`generated_sessions_share_reactors`](../../faber-compiler-host/tests/reactor_sessions.rs) combines generated sessions with wake coalescing and fairness checks.
- [`reference_hosted_turns_preserve_raw_history_and_usage`](../../faber-compiler-host/tests/reactor_sessions.rs) exercises shared compaction in a generated loop and passed in 0.01 s with a scripted provider.
- [`generated_mesh_two_way_correlated_conversations`](../../faber-compiler-host/tests/mesh_conversations.rs) exercises generated Mesh conversations. [`mesh_conversation_provenance_correlation_and_cleanup`](../../faber-compiler-host/src/hosted/conversation_test.rs) checks peer provenance and interrupted work. The separate process control `independent_processes_exchange_and_restart` passed in 0.44 s against merged authenticated Mesh with pinned identities and two processes on one machine. Its pipe-bridge mode passed in 0.35 s, including worker crash and EOF cleanup. [Issue #3827](https://github.com/faberlang/faber/issues/3827)

The three-mode parity case leaves compaction, Mesh and one-slot starvation to these component controls. Two-machine Mesh and replay of the exact interrupted transport correlation remain unverified. [Issue #3733](https://github.com/faberlang/faber/issues/3733) remains open.
