# Hosted agent parity receipt

The exact case `agent_hosted_parity_test::ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler` passed in **1.55 s** against the proposed hosted startup, including its bounded shutdown fix. It ran an actual `faber-bare` for ordinary and `--hosted` CLI modes and the public `prepare_hosted` API for embedding. The temporary CLI package used real CLI and host sources with agent code emitted by the installed Faber 1.44 release. This is pre-merge startup evidence, not a matching-source Stage-1 build.

The scoped invocation used a temporary package manifest and one exact test:

```sh
FABER_VERIFY_ONLY=1 CARGO_INCREMENTAL=0 cargo test --offline --features agent \
  --manifest-path <temporary-cli-manifest> --test hosted_parity_proof \
  agent_hosted_parity_test::ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler \
  -- --exact --nocapture
```

A local scripted HTTP provider and owned workspace supplied deterministic inputs. All three modes matched initial provider messages, assistant tool-call IDs and order, compiler and workspace outputs, final text, and usage. A read-only write was denied; final synthesis omitted tools. Hosted and embedded catalogs matched; the ordinary catalog intentionally lacked `history_lookup`. A second script edited the workspace, then held two filtered read-only child requests at a barrier before answering either; all three modes produced the expected reads, denied writes and unique completion notes. Hosted interruption of a pending HTTP request and a running registered shell tool completed with no unconfirmed operations. Environment and workspace state were isolated; the fixture uses bounded watchdogs.

Separate generated-loop evidence for shared compaction, `reference_hosted_turns_preserve_raw_history_and_usage`, passed in 0.01 s with a scripted provider. Preliminary authenticated Mesh evidence, `independent_processes_exchange_and_restart`, passed in 0.34 s against a pre-merge Mesh snapshot with pinned identities and two processes on one machine; rerun it against merged dependencies before treating that result as final. These controls do not establish CLI/embedding parity for compaction or Mesh. Two-machine Mesh, interrupted transport replay, peer-message provenance, and a one-slot starvation matrix across all three entry points remain unverified. This is not evidence that #3733 is resolved.
