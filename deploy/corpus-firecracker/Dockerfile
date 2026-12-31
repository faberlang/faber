# syntax=docker/dockerfile:1.7
# Multi-stage Firecracker microVM image for one corpus check-tier target language.
#
# Usage:
#   docker build -f deploy/corpus-firecracker/Dockerfile \
#     --build-arg TARGET_LANG=rust \
#     -t faber-corpus-worker-rust .
#
# Supported TARGET_LANG values:
#   rust | go | c | ts | python | fortran | haskell | odin | pascal | cobol | llvm | wgsl

ARG TARGET_LANG=c

FROM rust:1.88-slim-bookworm AS builder
WORKDIR /src
# Copy the full workspace context so Cargo resolves the locked root manifest verbatim,
# while still building only the thin standalone worker binary (no radix or Cranelift codegen).
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --locked --release -p faber-corpus-worker \
    && cp target/release/faber-corpus-worker /usr/local/bin/faber-corpus-worker

FROM debian:bookworm-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/local/bin/faber-corpus-worker /usr/local/bin/faber-corpus-worker
RUN useradd --system --create-home --shell /usr/sbin/nologin worker

# --- Per-language target stages ---

FROM base AS target-c
RUN apt-get update && apt-get install -y --no-install-recommends clang \
    && rm -rf /var/lib/apt/lists/*
COPY tools/corpus-workers/c-go /opt/corpus-workers/c-go

FROM base AS target-go
RUN apt-get update && apt-get install -y --no-install-recommends golang-go \
    && rm -rf /var/lib/apt/lists/*
COPY tools/corpus-workers/c-go /opt/corpus-workers/c-go

FROM base AS target-rust
COPY --from=rust:1.88-slim-bookworm /usr/local/rustup /usr/local/rustup
COPY --from=rust:1.88-slim-bookworm /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH="/usr/local/cargo/bin:${PATH}"

FROM base AS target-ts
RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm \
    && npm install -g --no-audit --no-fund typescript \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/*
COPY tools/corpus-workers/ts /opt/corpus-workers/ts

FROM base AS target-python
RUN apt-get update && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*
COPY tools/corpus-workers/python /opt/corpus-workers/python

FROM base AS target-fortran
RUN apt-get update && apt-get install -y --no-install-recommends gfortran \
    && rm -rf /var/lib/apt/lists/*

FROM base AS target-haskell
RUN apt-get update && apt-get install -y --no-install-recommends ghc \
    && rm -rf /var/lib/apt/lists/*

FROM base AS target-pascal
RUN apt-get update && apt-get install -y --no-install-recommends fp-compiler \
    && rm -rf /var/lib/apt/lists/*

FROM base AS target-cobol
RUN apt-get update && apt-get install -y --no-install-recommends gnucobol \
    && rm -rf /var/lib/apt/lists/*

FROM base AS target-llvm
RUN apt-get update && apt-get install -y --no-install-recommends llvm \
    && rm -rf /var/lib/apt/lists/*

# Odin and WGSL (`naga`) are not packaged in Debian bookworm; install via upstream release
# or a custom layer derived from `base` and copy the binary into /usr/local/bin.
FROM base AS target-odin
RUN apt-get update && apt-get install -y --no-install-recommends clang \
    && rm -rf /var/lib/apt/lists/*

FROM base AS target-wgsl

FROM target-${TARGET_LANG} AS final
ARG TARGET_LANG
ENV TARGET_LANG=${TARGET_LANG}
USER worker
WORKDIR /home/worker
# Default entrypoint uses `faber-corpus-worker`; pass --connect/--targets/--tls-* via fly.toml or CMD.
ENTRYPOINT ["/usr/local/bin/faber-corpus-worker"]
CMD ["--probe-only"]
