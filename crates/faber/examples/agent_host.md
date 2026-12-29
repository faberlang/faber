# Embedding the generated agent

`agent_host.rs` is a second host for the generated agent. It prepares the same
compiler and workspace services as `faber agent`, registers a host tool before
installation, and regains control after the agent returns. Its gateway binds
only to an ephemeral loopback port and returns a scripted OpenAI-format turn;
no provider or real credential is needed. A child process runs with an empty
home, working directory and environment, so user and project agent settings do
not enter the turn. The fixture supplies its own synthetic key.

With generated agent sources available and an agent-enabled `faber-bare` built
from the same revision, run:

```sh
cargo run --locked -p faber --features agent --example agent_host -- /absolute/path/to/faber-bare
```

The example checks the live advertised catalog, then calls the compiler, the
host tool and a workspace reader with stable IDs. It also requests a denied
write and an unknown tool, checks every result and the final text, and verifies
that the denied file was not created. A missing root exercises a startup error.
It repeats the same scripted turn through the ordinary CLI in a fresh process;
the custom tool is intentionally unknown there because that host did not
register it.

Host installation is process-global and currently one-shot. The installed host
cannot be replaced or uninstalled, and generated agent I/O and configuration
still use process-level facilities. Run independent sessions in separate
processes when they need different hosts or isolated configuration. The example
uses bounded gateway waits, but does not impose a general timeout on agent or
CLI execution.
